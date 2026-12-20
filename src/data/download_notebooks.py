"""Download the practice notebooks from Google Drive into ``data/raw/``.

The notebooks live in two Google Drive accounts:

* ``drive_88`` -> notebooks 1-27
* ``drive_44`` -> notebooks 28-266

The script only ever asks Google for **read-only** access
(``drive.readonly``), so it cannot modify, move or delete anything in Drive.
Downloaded copies are marked read-only on disk, and later pipeline steps must
read from ``data/raw/`` and write their output to ``data/interim/`` or
``data/processed/``.

A file is downloaded when its name starts with "bhushan" (any casing, so
``Bhushan_Practice 2``, ``bhushan-practice-1``, ``Bhushan_practice233a`` all
match) and it is a Jupyter / Colab notebook. Everything else that starts with
"bhushan" is still written to the manifest with a ``skipped_*`` status, so
nothing disappears silently. Parsing notebook numbers and checking for gaps in
1-266 is the job of the separate inventory step.

One-time setup:

1. Put the OAuth client JSON from Google Cloud in ``secrets/client_secret.json``.
2. ``pip install -r requirements.txt``

Usage (from the project root)::

    python -m src.data.download_notebooks --dry-run     # list only
    python -m src.data.download_notebooks               # both accounts
    python -m src.data.download_notebooks --account drive_88
    python -m src.data.download_notebooks --keep-list data/raw/review_list.csv

``--keep-list`` takes a CSV with a ``drive_file_id`` column (for example a
reviewed copy of the manifest). Only notebooks whose id is in that file are
downloaded; the rest are recorded as ``skipped_not_in_keep_list``.

On the first run for each account a browser window opens; sign in with the
Gmail account that matches the label printed in the terminal.
"""

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import stat
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
SECRETS_DIR = PROJECT_DIR / "secrets"
RAW_DIR = PROJECT_DIR / "data" / "raw"
CLIENT_SECRET_FILE = SECRETS_DIR / "client_secret.json"
ACCOUNTS_FILE = SECRETS_DIR / "accounts.json"
MANIFEST_FILE = RAW_DIR / "download_manifest.csv"

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

# Label -> which notebooks are expected there (shown to the user at sign-in).
ACCOUNTS = {
    "drive_88": "notebooks 1-27",
    "drive_44": "notebooks 28-266",
}

# Optional leading numbering such as "11." or "12 - " is allowed before
# "bhushan" (e.g. "11.Bhushan practice 185_...").
NAME_PATTERN = re.compile(r"^[\s\d._-]*bhushan", re.IGNORECASE)
NOTEBOOK_MIME_TYPES = {
    "application/vnd.google.colaboratory",
    "application/x-ipynb+json",
}
FOLDER_MIME = "application/vnd.google-apps.folder"
SHORTCUT_MIME = "application/vnd.google-apps.shortcut"
GOOGLE_NATIVE_PREFIX = "application/vnd.google-apps."
WINDOWS_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

DRIVE_FIELDS = (
    "nextPageToken, files(id, name, mimeType, size, md5Checksum, "
    "createdTime, modifiedTime, ownedByMe)"
)

MANIFEST_COLUMNS = [
    "account",
    "drive_email",
    "drive_file_id",
    "drive_name",
    "mime_type",
    "size_bytes",
    "md5",
    "created_time",
    "modified_time",
    "owned_by_me",
    "local_file",
    "status",
    "note",
]

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Pure helpers (no Google libraries needed, easy to unit test)                #
# --------------------------------------------------------------------------- #
def is_bhushan_file(name):
    """Return True if a Drive file name starts with "bhushan" (any case).

    Leading numbering made of digits, dots, dashes, underscores or spaces is
    ignored, so ``11.Bhushan practice 185_...`` also matches.

    Args:
        name: File name as shown in Google Drive.

    Returns:
        bool: True for names such as ``Bhushan_Practice 2``,
        ``bhushan-practice-1`` or ``11.Bhushan practice 185``; False for
        ``Copy of Bhushan ...`` or ``del-Bhushan ...``.
    """
    return bool(NAME_PATTERN.match(name or ""))


def classify(drive_file):
    """Decide what to do with one Drive file that matched the name filter.

    Args:
        drive_file: Dict from the Drive API ``files.list`` response.

    Returns:
        str: ``"download"`` for notebooks, otherwise a ``skipped_*`` status
        explaining why the file is not downloaded.
    """
    mime = drive_file.get("mimeType", "")
    name = drive_file.get("name", "")
    if mime == SHORTCUT_MIME:
        return "skipped_shortcut"
    if mime == FOLDER_MIME:
        return "skipped_folder"
    if mime in NOTEBOOK_MIME_TYPES or name.lower().endswith(".ipynb"):
        return "download"
    if mime.startswith(GOOGLE_NATIVE_PREFIX):
        return "skipped_google_native"
    return "skipped_not_notebook"


def safe_filename(name):
    """Turn a Drive file name into a valid Windows file name ending in .ipynb.

    Characters Windows does not allow are replaced with ``_``; the original
    name is kept in the manifest.

    Args:
        name: File name as shown in Google Drive.

    Returns:
        str: File name safe to create on Windows, always ending in ``.ipynb``.
    """
    cleaned = WINDOWS_BAD_CHARS.sub("_", name).strip().rstrip(".")
    if not cleaned.lower().endswith(".ipynb"):
        cleaned += ".ipynb"
    return cleaned


def assign_local_names(drive_files):
    """Give every notebook a unique local file name within one account.

    Files are sorted by name, created time and id so the result is the same
    on every run. The first file with a given name keeps it; later duplicates
    get ``__<first 8 chars of Drive id>`` added before ``.ipynb``. The
    comparison ignores case because Windows file names are case-insensitive.

    Args:
        drive_files: List of Drive file dicts that will be downloaded.

    Returns:
        dict: Drive file id -> local file name.
    """
    ordered = sorted(
        drive_files,
        key=lambda f: (f["name"], f.get("createdTime", ""), f["id"]),
    )
    used = set()
    names = {}
    for f in ordered:
        local = safe_filename(f["name"])
        if local.lower() in used:
            stem = local[: -len(".ipynb")]
            local = f"{stem}__{f['id'][:8]}.ipynb"
        used.add(local.lower())
        names[f["id"]] = local
    return names


def md5_of(path):
    """Return the hex MD5 checksum of a local file.

    Args:
        path: Path to the file.

    Returns:
        str: Lower-case hex digest, comparable to Drive's ``md5Checksum``.
    """
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_read_only(path):
    """Mark a file read-only so later steps cannot overwrite the original.

    Args:
        path: Path to the file.
    """
    os.chmod(path, stat.S_IREAD)


def make_writable(path):
    """Clear the read-only flag so an updated Drive version can replace it.

    Args:
        path: Path to the file.
    """
    os.chmod(path, stat.S_IREAD | stat.S_IWRITE)


# --------------------------------------------------------------------------- #
# Google Drive access                                                         #
# --------------------------------------------------------------------------- #
def load_account_emails():
    """Read the label -> Gmail mapping saved after earlier sign-ins.

    Returns:
        dict: e.g. ``{"drive_88": "...@gmail.com"}``; empty if none yet.
    """
    if ACCOUNTS_FILE.exists():
        return json.loads(ACCOUNTS_FILE.read_text(encoding="utf-8"))
    return {}


def save_account_emails(mapping):
    """Write the label -> Gmail mapping to ``secrets/accounts.json``.

    Args:
        mapping: Dict of account label to Gmail address.
    """
    ACCOUNTS_FILE.write_text(json.dumps(mapping, indent=2), encoding="utf-8")


def get_credentials(label):
    """Load saved credentials for an account, or sign in through the browser.

    Args:
        label: Account label, ``drive_88`` or ``drive_44``.

    Returns:
        google.oauth2.credentials.Credentials: Read-only Drive credentials.
    """
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    token_file = SECRETS_DIR / f"token_{label}.json"
    creds = None
    if token_file.exists():
        creds = Credentials.from_authorized_user_file(str(token_file), SCOPES)

    if creds and creds.valid:
        return creds
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            token_file.write_text(creds.to_json(), encoding="utf-8")
            return creds
        except Exception as exc:  # token revoked or expired for good
            logger.warning("Saved login for %s no longer works (%s); "
                           "signing in again.", label, exc)

    if not CLIENT_SECRET_FILE.exists():
        sys.exit(f"Missing {CLIENT_SECRET_FILE}. Download the OAuth client "
                 "JSON from Google Cloud and save it there.")

    print(f"\n>>> Sign in with the Google account for {label} "
          f"({ACCOUNTS[label]}). A browser window will open.\n")
    flow = InstalledAppFlow.from_client_secrets_file(
        str(CLIENT_SECRET_FILE), SCOPES)
    creds = flow.run_local_server(port=0, prompt="select_account")
    token_file.write_text(creds.to_json(), encoding="utf-8")
    return creds


def connect(label):
    """Sign in to one account and check it is not the other account's login.

    Args:
        label: Account label, ``drive_88`` or ``drive_44``.

    Returns:
        tuple: ``(service, email)`` - a Drive v3 client and the signed-in Gmail.
    """
    from googleapiclient.discovery import build

    creds = get_credentials(label)
    service = build("drive", "v3", credentials=creds, cache_discovery=False)
    email = service.about().get(fields="user(emailAddress)").execute()[
        "user"]["emailAddress"]

    emails = load_account_emails()
    for other, other_email in emails.items():
        if other != label and other_email.lower() == email.lower():
            (SECRETS_DIR / f"token_{label}.json").unlink(missing_ok=True)
            sys.exit(f"{email} is already used for {other}. Run again and "
                     f"sign in with the other account for {label}.")
    emails[label] = email
    save_account_emails(emails)
    logger.info("%s: signed in as %s", label, email)
    return service, email


def list_bhushan_files(service):
    """List every non-trashed Drive file whose name starts with "bhushan".

    Drive's own search cannot do "starts with, ignoring case" reliably, so all
    files are listed page by page and filtered locally.

    Args:
        service: Drive v3 client from :func:`connect`.

    Returns:
        list: Drive file dicts that passed :func:`is_bhushan_file`.
    """
    matches = []
    page_token = None
    while True:
        resp = service.files().list(
            q=f"trashed = false and mimeType != '{FOLDER_MIME}'",
            fields=DRIVE_FIELDS,
            pageSize=1000,
            pageToken=page_token,
            spaces="drive",
        ).execute()
        matches.extend(f for f in resp.get("files", [])
                       if is_bhushan_file(f.get("name")))
        page_token = resp.get("nextPageToken")
        if not page_token:
            return matches


def download_file(service, file_id, dest):
    """Download one Drive file to ``dest`` via a temporary file.

    Args:
        service: Drive v3 client.
        file_id: Drive file id.
        dest: Final local path.
    """
    from googleapiclient.http import MediaIoBaseDownload

    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as fh:
        downloader = MediaIoBaseDownload(
            fh, service.files().get_media(fileId=file_id))
        done = False
        while not done:
            _, done = downloader.next_chunk()
    if dest.exists():
        make_writable(dest)
    os.replace(tmp, dest)


# --------------------------------------------------------------------------- #
# Main flow                                                                   #
# --------------------------------------------------------------------------- #
def manifest_row(label, email, f, local_file, status, note=""):
    """Build one manifest row.

    Args:
        label: Account label.
        email: Signed-in Gmail for the account.
        f: Drive file dict.
        local_file: Path relative to ``data/raw/`` or ``""``.
        status: Outcome such as ``downloaded`` or ``skipped_not_notebook``.
        note: Optional extra detail.

    Returns:
        dict: Row keyed by :data:`MANIFEST_COLUMNS`.
    """
    return {
        "account": label,
        "drive_email": email,
        "drive_file_id": f["id"],
        "drive_name": f["name"],
        "mime_type": f.get("mimeType", ""),
        "size_bytes": f.get("size", ""),
        "md5": f.get("md5Checksum", ""),
        "created_time": f.get("createdTime", ""),
        "modified_time": f.get("modifiedTime", ""),
        "owned_by_me": f.get("ownedByMe", ""),
        "local_file": local_file,
        "status": status,
        "note": note,
    }


def load_keep_ids(path):
    """Read the Drive file ids to download from a reviewed CSV.

    Args:
        path: CSV file with a ``drive_file_id`` column. Rows the user deleted
            from it are not downloaded.

    Returns:
        set: Drive file ids to keep.
    """
    path = Path(path).resolve()
    if path == MANIFEST_FILE.resolve():
        sys.exit("--keep-list cannot be download_manifest.csv itself (it is "
                 "rewritten on every run). Use a reviewed copy instead.")
    if not path.exists():
        sys.exit(f"Keep list not found: {path}")
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if "drive_file_id" not in (reader.fieldnames or []):
            sys.exit(f"{path.name} has no 'drive_file_id' column.")
        ids = {(r.get("drive_file_id") or "").strip() for r in reader}
    ids.discard("")
    if not ids:
        sys.exit(f"{path.name} has no drive_file_id values.")
    logger.info("Keep list %s: %d notebooks", path.name, len(ids))
    return ids


def process_account(label, dry_run, keep_ids=None):
    """List, download and record all matching files for one account.

    Args:
        label: Account label, ``drive_88`` or ``drive_44``.
        dry_run: If True, only list what would be downloaded.
        keep_ids: Optional set of Drive file ids; notebooks not in it are
            skipped as ``skipped_not_in_keep_list``.

    Returns:
        list: Manifest rows for this account.
    """
    service, email = connect(label)
    files = list_bhushan_files(service)
    logger.info("%s: %d files start with 'bhushan'", label, len(files))

    def status_of(f):
        status = classify(f)
        if status == "download" and keep_ids is not None \
                and f["id"] not in keep_ids:
            return "skipped_not_in_keep_list"
        return status

    to_download = [f for f in files if status_of(f) == "download"]
    local_names = assign_local_names(to_download)
    out_dir = RAW_DIR / label
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for f in sorted(files, key=lambda x: x["name"].lower()):
        status = status_of(f)
        if status != "download":
            logger.warning("%s: skipped %r (%s, %s)", label, f["name"],
                           status, f.get("mimeType"))
            rows.append(manifest_row(label, email, f, "", status))
            continue

        dest = out_dir / local_names[f["id"]]
        rel = dest.relative_to(RAW_DIR).as_posix()
        drive_md5 = f.get("md5Checksum", "")

        if dest.exists() and drive_md5 and md5_of(dest) == drive_md5:
            rows.append(manifest_row(label, email, f, rel, "unchanged"))
            continue
        if dry_run:
            rows.append(manifest_row(label, email, f, rel, "would_download"))
            continue

        try:
            download_file(service, f["id"], dest)
            note = ""
            if drive_md5 and md5_of(dest) != drive_md5:
                note = "md5 mismatch after download"
                logger.warning("%s: %s for %r", label, note, f["name"])
            make_read_only(dest)
            rows.append(manifest_row(label, email, f, rel, "downloaded", note))
            logger.info("%s: downloaded %s", label, rel)
        except Exception as exc:  # keep going; failure is in the manifest
            logger.error("%s: failed %r: %s", label, f["name"], exc)
            rows.append(manifest_row(label, email, f, rel, "failed", str(exc)))
    return rows


def write_manifest(new_rows, accounts_done):
    """Write the manifest, keeping rows of accounts not processed this run.

    Args:
        new_rows: Rows produced in this run.
        accounts_done: Labels processed in this run (their old rows are
            replaced).
    """
    kept = []
    if MANIFEST_FILE.exists():
        with open(MANIFEST_FILE, newline="", encoding="utf-8") as fh:
            kept = [r for r in csv.DictReader(fh)
                    if r.get("account") not in accounts_done]
    with open(MANIFEST_FILE, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(kept + new_rows)


def summarize(rows):
    """Print counts per account and status.

    Args:
        rows: Manifest rows from this run.
    """
    counts = {}
    for r in rows:
        key = (r["account"], r["status"])
        counts[key] = counts.get(key, 0) + 1
    print("\nSummary")
    for (account, status), n in sorted(counts.items()):
        print(f"  {account:9} {status:22} {n}")


def main(argv=None):
    """Command-line entry point.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--account", choices=[*ACCOUNTS, "all"], default="all",
                        help="which Drive account to download (default: all)")
    parser.add_argument("--dry-run", action="store_true",
                        help="list matching files without downloading")
    parser.add_argument("--keep-list", metavar="CSV",
                        help="download only notebooks whose drive_file_id "
                             "is in this CSV (e.g. data/raw/review_list.csv)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    SECRETS_DIR.mkdir(exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    keep_ids = load_keep_ids(args.keep_list) if args.keep_list else None

    labels = list(ACCOUNTS) if args.account == "all" else [args.account]
    rows = []
    for label in labels:
        rows.extend(process_account(label, args.dry_run, keep_ids))

    if keep_ids is not None and args.account == "all":
        found = {r["drive_file_id"] for r in rows}
        for missing in sorted(keep_ids - found):
            logger.warning("Keep-list id %s was not found in Drive (deleted, "
                           "trashed or renamed so it no longer matches?)",
                           missing)

    write_manifest(rows, set(labels))
    summarize(rows)
    print(f"\nManifest: {MANIFEST_FILE.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()

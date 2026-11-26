"""One-time helper: log in to YouTube and save the login to GitHub Secrets.

Usage (once, from the project folder):
    .venv\\Scripts\\python tools\\get_youtube_token.py
It asks for the OAuth Client ID and secret, opens a browser for the Google login,
then saves YT_CLIENT_ID, YT_CLIENT_SECRET and YT_REFRESH_TOKEN with the GitHub CLI.
Nothing is printed or written to disk.
"""
import argparse
import getpass
import http.server
import subprocess
import sys
import urllib.parse
import webbrowser

import requests

PORT = 8765
REDIRECT = f"http://127.0.0.1:{PORT}"
SCOPES = "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.readonly"
DEFAULT_REPO = "saravanan2736/leo-factory"


def save_secret(repo, name, value):
    r = subprocess.run(["gh", "secret", "set", name, "-R", repo], input=value, text=True,
                       capture_output=True)
    if r.returncode != 0:
        sys.exit(f"Could not save {name}: {r.stderr.strip()}")
    print(f"  saved {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--print", action="store_true", help="print the token instead of saving it")
    args = ap.parse_args()

    client_id = input("OAuth Client ID: ").strip()
    client_secret = getpass.getpass("OAuth Client secret (hidden): ").strip()
    if not client_id or not client_secret:
        sys.exit("Client ID and secret are required.")

    url = "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode({
        "client_id": client_id, "redirect_uri": REDIRECT, "response_type": "code",
        "scope": SCOPES, "access_type": "offline", "prompt": "consent"})
    box = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            box["code"] = q.get("code", [""])[0]
            box["error"] = q.get("error", [""])[0]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"Done. You can close this tab and go back to PowerShell.")

        def log_message(self, *a):
            pass

    print("\nOpening the Google login in your browser...\nIf it doesn't open, visit:\n" + url + "\n")
    webbrowser.open(url)
    http.server.HTTPServer(("127.0.0.1", PORT), Handler).handle_request()
    if not box.get("code"):
        sys.exit(f"Login did not complete ({box.get('error') or 'no code'}).")

    r = requests.post("https://oauth2.googleapis.com/token", data={
        "code": box["code"], "client_id": client_id, "client_secret": client_secret,
        "redirect_uri": REDIRECT, "grant_type": "authorization_code"}, timeout=30)
    if r.status_code != 200:
        sys.exit(f"Token exchange failed: {r.text[:300]}")
    token = r.json().get("refresh_token")
    if not token:
        sys.exit("Google did not return a refresh token. Remove the app's access at "
                 "https://myaccount.google.com/permissions and run this again.")

    # Confirm which channel this login belongs to
    ch = requests.get("https://www.googleapis.com/youtube/v3/channels",
                      params={"part": "snippet", "mine": "true"},
                      headers={"Authorization": f"Bearer {r.json()['access_token']}"}, timeout=30)
    items = ch.json().get("items", []) if ch.ok else []
    print("\nLogged in to channel:", items[0]["snippet"]["title"] if items else
          "(no YouTube channel on this account yet; create one at youtube.com first, then rerun)")

    if args.print:
        print("\nYT_REFRESH_TOKEN:\n" + token)
        return
    print("\nSaving to GitHub secrets of", args.repo)
    save_secret(args.repo, "YT_CLIENT_ID", client_id)
    save_secret(args.repo, "YT_CLIENT_SECRET", client_secret)
    save_secret(args.repo, "YT_REFRESH_TOKEN", token)
    print("Done.")


if __name__ == "__main__":
    main()

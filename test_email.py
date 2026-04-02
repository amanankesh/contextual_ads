from utils.email import OAuth2SMTPMailer
from dotenv import find_dotenv, load_dotenv
import os

load_dotenv(find_dotenv())

import requests
import webbrowser
import urllib.parse

# Your Azure app info
tenant_id = os.environ['TENANT_ID']
client_id = os.environ['CLIENT_ID']
client_secret = os.environ['SECRET_VALUE']
REDIRECT_URI = "http://localhost"  # Must match app registration

# # Step 1: Get Authorization Code
# auth_url = f"https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/authorize?" + urllib.parse.urlencode({
#     "client_id": client_id,
#     "response_type": "code",
#     "redirect_uri": REDIRECT_URI,
#     "response_mode": "query",
#     "scope": "offline_access https://outlook.office365.com/SMTP.Send"
# })

# print("Opening browser to authenticate...")
# webbrowser.open(auth_url)

# # Step 2: After you login, you'll be redirected to something like:
# # http://localhost/?code=xxxxxxxxxxxxxxxxxxxx

# # Manually copy the ?code=... from URL and paste here:
# authorization_code = input("Paste authorization code: ")

# # Step 3: Exchange code for tokens
# token_url = f"https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/token"

# token_data = {
#     "grant_type": "authorization_code",
#     "code": authorization_code,
#     "redirect_uri": REDIRECT_URI,
#     "client_id": client_id,
#     "client_secret": client_secret,
#     "scope": "offline_access https://outlook.office365.com/SMTP.Send"
# }

# r = requests.post(token_url, data=token_data)
# r.raise_for_status()
# tokens = r.json()

# print("Access Token:", tokens["access_token"][:50], "...")
# print("Refresh Token:", tokens["refresh_token"][:50], "...")

# # Save tokens securely for reuse
# with open("tokens.json", "w") as f:
#     import json
#     json.dump(tokens, f)

# print("Tokens saved!")

username = 'notifications.wizard@jiostar.com'

mailer = OAuth2SMTPMailer(
                            client_id=client_id, 
                            client_secret=client_secret, 
                            tenant_id=tenant_id, 
                            username=username
                        )
mailer.send_email(
                    subject="Notification!!",
                    body="Blind CC!! You don't know who received this email!!",
                    # attachments=['/Users/suraj.yadwad/Projects/contextual_advertisement/generic_code/cost_estimate.xlsx'],
                    bcc_addrs=["suraj.yadwad@jiostar.com", "rishabh.prakash@jiostar.com", "gayatrivailaya.tpa@jiostar.com"]
                )
import requests
url = "https://wgms.ch/downloads/wgms-amce-2025-02b.zip"
r = requests.get(url)
with open("test.zip", 'wb') as fd:
    fd.write(r.content)
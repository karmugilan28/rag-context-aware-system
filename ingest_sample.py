"""Quick script to ingest the sample document into ContextForge."""
import urllib.request
import os

filepath = r"data\sample_docs\rag_knowledge_base.txt"
url = "http://localhost:8000/ingest"
boundary = "----FormBoundary7MA4YWxkTrZu0gW"

with open(filepath, "rb") as f:
    file_data = f.read()

filename = os.path.basename(filepath)

body = (
    "--" + boundary + "\r\n"
    'Content-Disposition: form-data; name="file"; filename="' + filename + '"\r\n'
    "Content-Type: text/plain\r\n\r\n"
).encode("utf-8") + file_data + ("\r\n--" + boundary + "--\r\n").encode("utf-8")

req = urllib.request.Request(
    url,
    data=body,
    method="POST",
    headers={"Content-Type": "multipart/form-data; boundary=" + boundary},
)

try:
    with urllib.request.urlopen(req) as resp:
        result = resp.read().decode("utf-8")
        print("SUCCESS:", result)
except urllib.error.HTTPError as e:
    print("HTTP Error:", e.code, e.read().decode("utf-8"))
except urllib.error.URLError as e:
    print("Connection Error - is the backend running on port 8000?", e)
except Exception as e:
    print("Error:", type(e).__name__, str(e))

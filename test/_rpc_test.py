import requests, json
r = requests.post('http://localhost:5080/rpc', json={"jsonrpc":"2.0","method":"wiki.search","params":{"query":"Bilal kaç yaşında"},"id":1}, timeout=120)
print(r.status_code)
print(r.text)

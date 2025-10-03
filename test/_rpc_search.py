import requests, json
payload = {
    "jsonrpc": "2.0",
    "method": "wiki.search",
    "params": {"query": "Bilal neyi amaçlıyor"},
    "id": 1
}
try:
    r = requests.post('http://localhost:5080/rpc', json=payload, timeout=120)
    print(r.status_code)
    print(r.text)
except Exception as e:
    print('ERROR', e)

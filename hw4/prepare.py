import hashlib
from pathlib import Path
from urllib.request import urlopen

URL = 'https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks/hw04_dpo_grpo/data/'
FILES = {
    'train': ('580526f3e24eb925a5eeae0211ce9df3a201b21cb924e1f3195b24030736849d', 7173),
    'dev': ('6e81b459044e220ed198f35a109005287dcd5d8f1b9f67e339e012f072fcabe2', 300),
    'test_inputs': ('4a21b4eb450162769fca6a3ca9d366a3139f14f082785a5410be3b59f680fc08', 1319)
}


def main():
    Path('data').mkdir(exist_ok=True)
    for name, (digest, count) in FILES.items():
        path = Path('data', name + '.jsonl')
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(URL + path.name, timeout=90) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != digest or len(data.splitlines()) != count:
            raise ValueError(f'Unexpected file: {path}')
        if not path.exists():
            path.write_bytes(data)
        print(name, count)


if __name__ == '__main__':
    main()

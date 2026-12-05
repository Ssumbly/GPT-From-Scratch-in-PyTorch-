"""Download the TinyShakespeare corpus (~1.1 MB) into data/input.txt.

Source: Andrej Karpathy's char-rnn repository (public-domain Shakespeare).
Run once before training:

    python data/prepare_data.py
"""

import os
import urllib.request

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT = os.path.join(os.path.dirname(__file__), "input.txt")


def main():
    if os.path.exists(OUT) and os.path.getsize(OUT) > 100_000:
        print(f"already present: {OUT} ({os.path.getsize(OUT):,} bytes)")
        return
    print(f"downloading {URL} ...")
    urllib.request.urlretrieve(URL, OUT)
    print(f"saved {OUT} ({os.path.getsize(OUT):,} bytes)")


if __name__ == "__main__":
    main()

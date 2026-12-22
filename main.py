"""Kullanım: python main.py "sorun" """

import sys

from graph.graph import app


def main() -> None:
    question = " ".join(sys.argv[1:]).strip() or input("Soru: ").strip()
    if not question:
        sys.exit("Soru boş olamaz.")

    result = app.invoke({"question": question})

    print("\n" + result["generation"])
    if result["verdict"] != "useful":
        print(f"\nUyarı: bu cevap kalite kontrolünden geçemedi ({result['verdict']}).")


if __name__ == "__main__":
    main()

from src.train import train_and_evaluate


def main() -> None:
    results = train_and_evaluate()
    print("\nModel comparison:")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()

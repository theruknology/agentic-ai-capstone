"""Print every screened CV, best match first. Run: python -m src.summary"""
from src import reports


def main() -> None:
    rows = reports.load_all()
    if not rows:
        print("No reports yet.")
        return
    for row in rows:
        flag = "  needs review" if row["needs_review"] else ""
        print(f"{row['match_score']:5.0f}  {row['name']}{flag}")
    print(f"\n{len(rows)} screened, average {sum(r['match_score'] for r in rows) / len(rows):.0f}")


if __name__ == "__main__":
    main()

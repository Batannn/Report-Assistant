import argparse
from pathlib import Path
from dotenv import load_dotenv
from src.research_assistant.pipeline import run_research_pipeline
from src.research_assistant.summarize.lab_data import summarize_lab_data


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Research Assistant – Scientific Helper")
    parser.add_argument("--topic", type=str, required=True, help="Research topic to investigate")
    parser.add_argument("--papers", type=int, default=5, help="Number of papers to retrieve")
    parser.add_argument("--depth", type=str, default="Standard", choices=["Brief", "Standard", "Detailed"])
    parser.add_argument("--out", type=str, default="report.md", help="Output Markdown file path")
    parser.add_argument("--lab-data", type=Path, help="Lab measurements (.csv or .xlsx) to include in the report")
    args = parser.parse_args()

    lab_data = None
    if args.lab_data:
        try:
            lab_data = summarize_lab_data(args.lab_data.read_bytes(), args.lab_data.name)
        except (OSError, ValueError) as exc:
            parser.error(f"--lab-data: {exc}")

    report = run_research_pipeline(
        topic=args.topic,
        max_papers=args.papers,
        depth=args.depth,
        on_progress=lambda msg: print(f"[INFO] {msg}"),
        lab_data=lab_data,
    )

    output_path = Path(args.out)
    output_path.write_text(report.markdown_content, encoding="utf-8")
    print(f"\nDone! Report saved to {output_path.resolve()}")


if __name__ == "__main__":
    main()
import argparse
from pathlib import Path
from dotenv import load_dotenv
from src.research_assistant.errors import describe_error
from src.research_assistant.pipeline import run_research_pipeline
from src.research_assistant.report.citations import check_citations
from src.research_assistant.report.export import FORMATS
from src.research_assistant.summarize.lab_data import summarize_lab_data


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Research Assistant – Scientific Helper")
    parser.add_argument("--topic", type=str, required=True, help="Research topic to investigate")
    parser.add_argument("--papers", type=int, default=5, help="Number of papers to retrieve")
    parser.add_argument("--depth", type=str, default="Standard", choices=["Brief", "Standard", "Detailed"])
    parser.add_argument("--out", type=str, default="report.md", help=f"Output file, one of: {', '.join(FORMATS)}")
    parser.add_argument("--lab-data", type=Path, help="Lab measurements (.csv or .xlsx) to include in the report")
    parser.add_argument("--full-text", action="store_true", help="Also read the PDFs of arXiv papers (slower)")
    parser.add_argument("--from-year", type=int, help="Oldest publication year")
    parser.add_argument("--to-year", type=int, help="Newest publication year")
    parser.add_argument(
        "--keyword", action="append", help="Word that must appear in the title or abstract (can be repeated)"
    )
    args = parser.parse_args()
    if args.from_year and args.to_year and args.from_year > args.to_year:
        parser.error("--from-year must not be after --to-year")

    output_path = Path(args.out)
    output_format = FORMATS.get(output_path.suffix.lower())
    if output_format is None:
        parser.error(f"--out: unsupported file type '{output_path.suffix}', use one of {', '.join(FORMATS)}")

    lab_data = None
    if args.lab_data:
        try:
            lab_data = summarize_lab_data(args.lab_data.read_bytes(), args.lab_data.name)
        except (OSError, ValueError) as exc:
            parser.error(f"--lab-data: {exc}")

    try:
        report = run_research_pipeline(
            topic=args.topic,
            max_papers=args.papers,
            depth=args.depth,
            on_progress=lambda msg: print(f"[INFO] {msg}"),
            lab_data=lab_data,
            full_text=args.full_text,
            year_from=args.from_year,
            year_to=args.to_year,
            required_keywords=args.keyword,
        )
    except Exception as exc:
        message = describe_error(exc)
        if message is None:
            raise
        raise SystemExit(f"[ERROR] {message}") from exc

    output_path.write_bytes(output_format.export(report))
    for problem in check_citations(report):
        print(f"[CHECK] {problem}")
    print(f"\nDone! Report saved to {output_path.resolve()}")


if __name__ == "__main__":
    main()
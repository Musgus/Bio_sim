from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

from Bio import SeqIO

DATA_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = DATA_DIR / "Mus_musculus.GRCm39.cdna.all.fa"
DEFAULT_OUTPUT = DATA_DIR / "genes.fasta"


def subset_fasta(in_file: Path, out_file: Path, max_sequences: int = 200) -> int:
    """Copy up to `max_sequences` records from a FASTA source into a new file."""

    if not in_file.exists():
        raise FileNotFoundError(f"Input FASTA not found: {in_file}")

    count = 0
    with in_file.open("r", encoding="utf-8") as in_handle, out_file.open(
        "w", encoding="utf-8"
    ) as out_handle:
        for record in SeqIO.parse(in_handle, "fasta"):
            SeqIO.write(record, out_handle, "fasta")
            count += 1
            if count >= max_sequences:
                break

    return count


def parse_args() -> tuple[Path, Path, int]:
    parser = ArgumentParser(
        description="Crear un subconjunto manejable del FASTA grande para la visualización"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Ruta del FASTA original (por defecto: Mus_musculus...)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Ruta donde guardar el subset (por defecto: data/genes.fasta)",
    )
    parser.add_argument(
        "--max",
        type=int,
        default=500,
        help="Número máximo de secuencias a copiar",
    )
    args = parser.parse_args()
    return args.input, args.output, args.max


def main() -> None:
    input_path, output_path, max_seqs = parse_args()

    copied = subset_fasta(input_path, output_path, max_sequences=max_seqs)
    print(f"Listo, escribí {copied} secuencias en {output_path}")


if __name__ == "__main__":
    main()

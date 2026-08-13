#!/usr/bin/env python3
"""
Pipeline completo de pós‑processamento para forçar identidades e gerar visualizações.
Etapas (executadas em sequência se todos os argumentos forem fornecidos):
  1. Forçar 6 identidades a partir do CSV de tracking (force_identities)
  2. Aplicar o mapeamento ao CSV de comportamento
  3. Anotar o vídeo original com os IDs forçados
  4. Gerar gráficos de comportamento e comparativo de fragmentação

Exemplo de uso:
  python scripts/run_post_processing.py \
      --tracker-csv outputs/first_puppies/2_Tracker_Validation/FastTracker-BEST_frame_level.csv \
      --behavior-csv outputs/first_puppies/3_Behaviour_Validation/FastTrackerBEST_behavior_timeline_puppy_cam_short.csv \
      --original-video ../Data/raw/puppy_cam_short.mp4 \
      --output-dir outputs/first_puppies/forced \
      --expected-dogs 6 \
      --method mincost
"""

import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
from tracking_analysis.postprocessing.force import force_identities
from tracking_analysis.postprocessing.mapping import apply_mapping_to_behavior
from tracking_analysis.postprocessing.annotate import annotate_video_from_csv
from tracking_analysis.postprocessing.visualize import run_forced_visualization

def main():
    parser = argparse.ArgumentParser(description="Pós‑processamento completo: forçar IDs, anotar vídeo e gerar gráficos")
    parser.add_argument("--tracker-csv", required=True, help="CSV frame‑level do rastreador (FastTracker)")
    parser.add_argument("--behavior-csv", default=None, help="CSV de comportamento correspondente (opcional, mas recomendado para gráficos de comportamento)")
    parser.add_argument("--original-video", default=None, help="Vídeo original para anotar (opcional)")
    parser.add_argument("--output-dir", required=True, help="Diretório de saída para todos os artefatos")
    parser.add_argument("--expected-dogs", type=int, default=6)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--smooth-window", type=int, default=15)
    parser.add_argument("--max-trail-length", type=int, default=60)
    parser.add_argument("--method", choices=['greedy', 'mincost'], default='greedy',
                        help="Método de associação: 'greedy' (heurística rápida) ou 'mincost' (fluxo de custo mínimo, requer networkx)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Forçar identidades
    forced_tracker_csv = out_dir / "forced_tracker.csv"
    print("=== Etapa 1: Forçando identidades ===")
    force_identities(args.tracker_csv, str(forced_tracker_csv), args.expected_dogs, method=args.method)
    mapping_json = out_dir / "id_mapping.json"

    # 2. Se fornecido, aplicar mapeamento ao CSV de comportamento
    forced_behavior_csv = out_dir / "forced_behavior.csv"
    if args.behavior_csv:
        print("\n=== Etapa 2: Aplicando mapeamento ao CSV de comportamento ===")
        apply_mapping_to_behavior(args.behavior_csv, str(mapping_json), str(forced_behavior_csv))
    else:
        forced_behavior_csv = None

    # 3. Se fornecido, anotar vídeo original
    if args.original_video:
        print("\n=== Etapa 3: Anotando vídeo com IDs forçados ===")
        forced_video = out_dir / "forced_annotated.mp4"
        annotate_video_from_csv(args.original_video, str(forced_tracker_csv), str(forced_video), args.max_trail_length)

    # 4. Gerar visualizações (gráficos de comportamento) se tivermos CSV de comportamento forçado
    if forced_behavior_csv:
        print("\n=== Etapa 4: Gerando gráficos de comportamento ===")
        viz_dir = out_dir / "visualizations"
        run_forced_visualization(
            forced_csv=str(forced_behavior_csv),
            output_dir=str(viz_dir),
            original_csv=args.tracker_csv,   # para comparativo de fragmentação
            fps=args.fps,
            smooth_window=args.smooth_window,
        )

    print(f"\n✅ Pós‑processamento completo. Resultados em {out_dir.resolve()}")

if __name__ == "__main__":
    main()
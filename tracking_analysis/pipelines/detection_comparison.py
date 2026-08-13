# tracking_analysis/pipelines/detection_comparison.py
import itertools
import pandas as pd
from ultralytics import YOLO
from pathlib import Path

from tracking_analysis.config import (
    MODELS as DEFAULT_MODELS,
    CONF_THRESHOLDS,
    IOU_THRESHOLDS,
    IMG_SIZE,
    EXPECTED_DOGS,
    SMOOTH_WINDOW,
)
from tracking_analysis.visualization.model_plots import generate_plots


def setup_directories(base_output_dir: Path) -> tuple[Path, Path]:
    """Cria e retorna os diretórios para CSVs e Gráficos."""
    csv_dir = base_output_dir / "csvs"
    plots_dir = base_output_dir / "plots"
    csv_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    return csv_dir, plots_dir


def run_grid_search(
    video_path: str,
    models: dict,
    combinations: list[tuple[float, float]],
    img_size: int = 640,
    device: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Executa a inferência para todas as combinações de modelos, conf e iou."""
    all_rows = []
    summary_rows = []

    print(f"Iniciando Grid Search: {len(models)} Modelos x {len(combinations)} Combinações...")

    for conf, iou in combinations:
        print(f"\n--- Testando Configuração: CONF={conf} | IOU={iou} ---")
        for model_label, model_path in models.items():
            print(f"Executando: {model_label}")
            model = YOLO(model_path)
            results = model.predict(
                source=video_path,
                conf=conf,
                iou=iou,
                imgsz=img_size,
                stream=True,
                verbose=False,
                device=device,
            )

            frame_rows = []
            for frame_idx, result in enumerate(results):
                boxes = result.boxes
                dog_confs = []
                if boxes is not None and len(boxes) > 0:
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        cls_name = model.names[cls_id]
                        if cls_name == "dog":
                            dog_confs.append(float(box.conf[0]))

                dog_count = len(dog_confs)
                frame_rows.append({
                    "model": model_label,
                    "conf_threshold": conf,
                    "iou_threshold": iou,
                    "frame": frame_idx,
                    "dog_count": dog_count,
                    "has_detection": dog_count > 0,
                    "mean_confidence": sum(dog_confs) / dog_count if dog_count else 0,
                    "max_confidence": max(dog_confs) if dog_count else 0,
                    "min_confidence": min(dog_confs) if dog_count else 0,
                })
                all_rows.append(frame_rows[-1])

            df_model = pd.DataFrame(frame_rows)
            if not df_model.empty:
                summary_rows.append({
                    "model": model_label,
                    "conf_threshold": conf,
                    "iou_threshold": iou,
                    "total_frames": len(df_model),
                    "frames_with_detection": int(df_model["has_detection"].sum()),
                    "detection_rate": df_model["has_detection"].mean(),
                    "mean_dogs_per_frame": df_model["dog_count"].mean(),
                    "median_dogs_per_frame": df_model["dog_count"].median(),
                    "std_dogs_per_frame": df_model["dog_count"].std(),
                    "max_dogs_in_frame": df_model["dog_count"].max(),
                    "frames_with_5_or_more": int((df_model["dog_count"] >= 5).sum()),
                    "frames_with_6_or_more": int((df_model["dog_count"] >= 6).sum()),
                    "rate_5_or_more": (df_model["dog_count"] >= 5).mean(),
                    "rate_6_or_more": (df_model["dog_count"] >= 6).mean(),
                    "mean_confidence": df_model[df_model["dog_count"] > 0]["mean_confidence"].mean()
                    if (df_model["dog_count"] > 0).any() else 0,
                })

    return pd.DataFrame(all_rows), pd.DataFrame(summary_rows)


def run_detection_comparison(
    video_path: str,
    output_dir: str = "outputs/model_comparison_grid",
    device: int = 0,
    show_plots: bool = False,
    best_conf: bool = False,
    custom_models: dict = None,
) -> None:
    """
    Orquestração completa: grid search + gráficos.
    Se best_conf=True, usa apenas CONF=0.25, IOU=0.30.
    custom_models permite passar um dicionário de modelos específico.
    """
    out_dir = Path(output_dir)
    csv_dir, plots_dir = setup_directories(out_dir)

    # Usa modelos customizados se fornecidos, senão os padrões de config.py
    models = custom_models if custom_models is not None else DEFAULT_MODELS

    if best_conf:
        combinations = [(0.25, 0.30)]
    else:
        combinations = list(itertools.product(CONF_THRESHOLDS, IOU_THRESHOLDS))

    df_all, df_summary = run_grid_search(
        video_path=video_path,
        models=models,
        combinations=combinations,
        img_size=IMG_SIZE,
        device=device,
    )

    df_all.to_csv(csv_dir / "master_frame_level.csv", index=False)
    df_summary.to_csv(csv_dir / "master_summary.csv", index=False)

    generate_plots(
        df_all=df_all,
        df_summary=df_summary,
        plots_dir=plots_dir,
        models_dict=models,
        combinations=combinations,
        expected_dogs=EXPECTED_DOGS,
        smooth_window=SMOOTH_WINDOW,
        show_plots=show_plots,
    )

    print("\n✅ Extração e gráficos concluídos.")
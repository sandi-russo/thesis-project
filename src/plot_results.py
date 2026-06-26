import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper", font_scale=1.5)
PALETTE = "viridis"
OUT_DIR = "results/plots"


def generate_plots():
    csv_path = "results/model_results_final.csv"
    if not os.path.exists(csv_path):
        print(f"File non trovato: {csv_path}")
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(csv_path)

    plt.figure(figsize=(8, 6))
    sns.barplot(data=df, x='model', y='auc_roc', hue='model',
                palette=PALETTE, legend=False, errorbar='sd', capsize=0.1)
    plt.title('AUC-ROC per modello', pad=20, fontweight='bold')
    plt.xlabel('Modello', labelpad=10)
    plt.ylabel('AUC-ROC', labelpad=10)
    plt.ylim(0.97, 1.0)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/auc_roc_comparison.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.barplot(data=df, x='model', y='train_time_s', hue='model',
                palette=PALETTE, legend=False, errorbar='sd', capsize=0.1)
    plt.title('Tempi di addestramento', pad=20, fontweight='bold')
    plt.xlabel('Modello', labelpad=10)
    plt.ylabel('Secondi', labelpad=10)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/training_time_comparison.png", dpi=300)
    plt.close()

    df_mean = df.groupby('model').mean(numeric_only=True).reset_index()
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df_mean, x='train_time_s', y='auc_roc',
                    hue='model', s=300, palette=PALETTE)
    plt.title('Trade-off: accuratezza vs tempo', pad=20, fontweight='bold')
    plt.xlabel('Tempo medio (secondi)', labelpad=10)
    plt.ylabel('AUC-ROC media', labelpad=10)
    plt.legend(title='Modello', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/tradeoff_analysis.png", dpi=300)
    plt.close()

    print(f"Grafici salvati in {OUT_DIR}/")


def generate_benchmark_plot():
    csv_path = "results/benchmark.csv"
    if not os.path.exists(csv_path):
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(csv_path)

    plt.figure(figsize=(8, 6))
    sns.barplot(data=df, x='scenario', y='time_seconds',
                hue='scenario', palette=PALETTE, legend=False)
    plt.title('Tempo di estrazione per configurazione cluster', pad=20, fontweight='bold')
    plt.xlabel('Configurazione', labelpad=10)
    plt.ylabel('Secondi', labelpad=10)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/benchmark_infrastructure.png", dpi=300)
    plt.close()

    print(f"Benchmark plot salvato in {OUT_DIR}/")


if __name__ == "__main__":
    generate_plots()
    generate_benchmark_plot()
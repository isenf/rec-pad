# %%

import pandas as pd
from rec_pad.plots import plot_matrix
import matplotlib.pyplot as plt

# %%

# plek recall results and samples
results = {
    "Danio rerio": {
        "mRNA": 0.913,
        "ncRNA": 0.909
    },
    "Mus musculus": {
        "mRNA": 0.881,
        "ncRNA": 0.899
    },
    "Xenopus tropicalis": {
        "mRNA": 1.00,
        "ncRNA": 0.948,
    }
}

samples = {
    "Danio rerio": {
        "mRNA": 14493,
        "ncRNA": 419
    },
    "Mus musculus": {
        "mRNA": 26062,
        "ncRNA": 2963
    },
    "Xenopus tropicalis": {
        "mRNA": 8874,
        "ncRNA": 279
    }
}

# %%

def get_conf_matrix(
    recall: dict[str, dict[str, float]],
    samples: dict[str, dict[str, int]]
) -> list[list[int]]:
    tp = round(recall["mRNA"] * samples["mRNA"])
    fn = samples["mRNA"] - tp
    tn = round(recall["ncRNA"] * samples["ncRNA"])
    fp = samples["ncRNA"] - tn
    return [[tn, fp], [fn, tp]]

# %%

def get_precision(
    cm: list[list[int]]
) -> dict[str, float]:
    tn, fp = cm[0]
    fn, tp = cm[1]
    p_mrna = tp /(tp + fp) if tp + fp else 0
    p_ncrna = tn /(tn + fn) if tn + fn else 0
    return {
        "mRNA": p_mrna,
        "ncRNA": p_ncrna
    }

# %%

def get_recall(
    cm: list[list[int]]
) -> dict[str, float]:
    tn, fp = cm[0]
    fn, tp = cm[1]
    r_mrna = tp /(tp + fn) if tp + fn else 0
    r_ncrna = tn /(tn + fp) if tn + fp else 0
    return {
        "mRNA": r_mrna,
        "ncRNA": r_ncrna
    }

# %%

def get_f1_score(
    precision: dict[str, float],
    recall: dict[str, float]
) -> dict[str, float]:
    f1_mrna = (2*precision["mRNA"]*recall["mRNA"]/(precision["mRNA"] + recall["mRNA"])
               if precision["mRNA"] + recall["mRNA"] else 0.0)
    f1_ncrna= (2*precision["ncRNA"]*recall["ncRNA"]/(precision["ncRNA"] + recall["ncRNA"])
               if precision["ncRNA"] + recall["ncRNA"] else 0.0)
    return {
        "mRNA": f1_mrna,
        "ncRNA": f1_ncrna
    }

# %%

def get_accuracy(
    cm: list[list[int]]
) -> float:
    tn, fp = cm[0]
    fn, tp = cm[1]
    total = tn+fp+fn+tp
    return (tp+tn) /total if total else 0.0

# %%

def save_metrics(
    metrics: dict,
    filename: str="plek_metrics.csv"
) -> None:
    rows=[]
    for specie, data in metrics.items():
        for cls in ["mRNA", "ncRNA"]:
            rows.append({
                "species": specie,
                "class": cls,
                "global_accuracy": data["accuracy"],
                "precision": data["precision"][cls],
                "recall": data["recall"][cls],
                "f1_score": data["f1_score"][cls],
            })
    df = pd.DataFrame(rows)
    df.to_csv(filename, index=False)


# %%

if __name__ == '__main__':
    out_dir = "../output/plek"
    plek_metrics = {}
    for specie in results.keys():
        cm = get_conf_matrix(results[specie], samples[specie])
        acc = get_accuracy(cm)
        p = get_precision(cm)
        r = get_recall(cm)
        f1 = get_f1_score(p, r)
        plek_metrics[specie] = {
            "confusion_matrix": cm,
            "accuracy": acc,
            "precision": p,
            "recall": r,
            "f1_score": f1
        }
    save_metrics(plek_metrics, f"{out_dir}/plek_metrics.csv")
    for specie, metrics in plek_metrics.items():
        print(f"\n\n-- {specie} --")
        print("confusion matrix")
        cm = pd.DataFrame(
            metrics["confusion_matrix"],
            index=["actual ncRNA", "actual mRNA"],
            columns=["predicted ncRNA", "predicted mRNA"]
        )
        fig = plot_matrix(
            cm.values, row_labels=["lncRNA", "mRNA"], col_labels=["lncRNA", "mRNA"], 
            title=f"Confusion Matrix PLEK - {specie}")
        plt.close(fig)
        fig.savefig(f"{out_dir}/cm_{specie}.jpg")
        print(cm)
        print(f"\naccuracy: {plek_metrics[specie]["accuracy"]:.4f}")
        for metric in ["precision", "recall", "f1_score"]:
            print(f"\n{metric}")
            for cls, value in metrics[metric].items():
                print(f"{cls}: {value:.4f}")


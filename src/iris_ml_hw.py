"""
iris_ml_hw.py — Q7–Q9 on the Iris dataset.
Run:  python src/iris_ml_hw.py
Saves: figures/ and outputs/
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, auc
)
from sklearn.preprocessing import label_binarize

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
FIG_DIR  = os.path.join(BASE_DIR, "figures")
OUT_DIR  = os.path.join(BASE_DIR, "outputs")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

iris = datasets.load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

def q7_decision_trees():
    rows = []
    for depth in [1, 2, 3]:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_train, y_train)
        rows.append({
            "max_depth": depth,
            "train_accuracy": accuracy_score(y_train, clf.predict(X_train)),
            "test_accuracy":  accuracy_score(y_test,  clf.predict(X_test)),
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "q7_decision_tree_accuracies.csv"), index=False)
    print("\n[Q7] Decision Tree Accuracies saved -> outputs/q7_decision_tree_accuracies.csv")

def q8_knn_two_features():
    X2 = X[:, :2]  # sepal length & sepal width
    X2_train, X2_test, y2_train, y2_test = train_test_split(
        X2, y, test_size=0.30, stratify=y, random_state=42
    )

    def plot_boundary(k: int):
        knn = KNeighborsClassifier(n_neighbors=k).fit(X2_train, y2_train)
        h = 0.02
        x_min, x_max = X2[:, 0].min() - 1, X2[:, 0].max() + 1
        y_min, y_max = X2[:, 1].min() - 1, X2[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                             np.arange(y_min, y_max, h))
        Z = knn.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

        plt.figure()
        plt.contourf(xx, yy, Z, alpha=0.3)
        plt.scatter(X2_train[:, 0], X2_train[:, 1], c=y2_train, edgecolor='k', alpha=0.8, label="train")
        plt.scatter(X2_test[:, 0],  X2_test[:, 1],  c=y2_test,  marker='^', edgecolor='k', alpha=0.9, label="test")
        plt.xlabel(feature_names[0] + " (cm)")
        plt.ylabel(feature_names[1] + " (cm)")
        plt.title(f"kNN Decision Boundary (k={k})")
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, f"q8_knn_boundary_k{k}.png"), dpi=150)
        plt.close()

        return (
            accuracy_score(y2_train, knn.predict(X2_train)),
            accuracy_score(y2_test,  knn.predict(X2_test))
        )

    rows = []
    for k in [1, 3, 5, 10]:
        tr_acc, te_acc = plot_boundary(k)
        rows.append({"k": k, "train_accuracy": tr_acc, "test_accuracy": te_acc})

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "q8_knn_2feat_accuracies.csv"), index=False)
    print("[Q8] Decision boundaries saved -> figures/q8_knn_boundary_k*.png; accuracies -> outputs/q8_knn_2feat_accuracies.csv")

def q9_eval_knn5():
    knn5 = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
    y_pred = knn5.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    plt.figure()
    im = plt.imshow(cm, interpolation='nearest')
    plt.title("Confusion Matrix (kNN, k=5)")
    plt.colorbar(im)
    ticks = np.arange(len(target_names))
    plt.xticks(ticks, target_names, rotation=45)
    plt.yticks(ticks, target_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha='center', va='center')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "q9_confusion_matrix.png"), dpi=150)
    plt.close()

    rep_txt = classification_report(y_test, y_pred, target_names=target_names)
    with open(os.path.join(OUT_DIR, "q9_classification_report.txt"), "w") as f:
        f.write(rep_txt)
    report_df = pd.DataFrame(
        classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
    ).transpose()
    report_df.to_csv(os.path.join(OUT_DIR, "q9_classification_report.csv"))

    y_bin = label_binarize(y_test, classes=np.unique(y))
    y_prob = knn5.predict_proba(X_test)
    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(y_bin.shape[1]):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(y_bin.shape[1])]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(y_bin.shape[1]):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= y_bin.shape[1]
    macro_auc = auc(all_fpr, mean_tpr)

    plt.figure()
    for i in range(y_bin.shape[1]):
        plt.plot(fpr[i], tpr[i], label=f"{target_names[i]} AUC={roc_auc[i]:.3f}")
    plt.plot(all_fpr, mean_tpr, linestyle='--', label=f"Macro AUC={macro_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle=':')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC (kNN k=5)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "q9_roc_auc.png"), dpi=150)
    plt.close()

    print("[Q9] Confusion matrix/report/ROC saved -> figures/ and outputs/")

if __name__ == "__main__":
    q7_decision_trees()
    q8_knn_two_features()
    q9_eval_knn5()
    print("\nAll tasks done. See figures/ and outputs/.")
"""
iris_ml_hw.py — Q7–Q9 on the Iris dataset.
Run:  python src/iris_ml_hw.py
Saves: figures/ and outputs/
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, auc
)
from sklearn.preprocessing import label_binarize

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
FIG_DIR  = os.path.join(BASE_DIR, "figures")
OUT_DIR  = os.path.join(BASE_DIR, "outputs")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

iris = datasets.load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

def q7_decision_trees():
    rows = []
    for depth in [1, 2, 3]:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_train, y_train)
        rows.append({
            "max_depth": depth,
            "train_accuracy": accuracy_score(y_train, clf.predict(X_train)),
            "test_accuracy":  accuracy_score(y_test,  clf.predict(X_test)),
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "q7_decision_tree_accuracies.csv"), index=False)
    print("\n[Q7] Decision Tree Accuracies saved -> outputs/q7_decision_tree_accuracies.csv")

def q8_knn_two_features():
    X2 = X[:, :2]  # sepal length & sepal width
    X2_train, X2_test, y2_train, y2_test = train_test_split(
        X2, y, test_size=0.30, stratify=y, random_state=42
    )

    def plot_boundary(k: int):
        knn = KNeighborsClassifier(n_neighbors=k).fit(X2_train, y2_train)
        h = 0.02
        x_min, x_max = X2[:, 0].min() - 1, X2[:, 0].max() + 1
        y_min, y_max = X2[:, 1].min() - 1, X2[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                             np.arange(y_min, y_max, h))
        Z = knn.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

        plt.figure()
        plt.contourf(xx, yy, Z, alpha=0.3)
        plt.scatter(X2_train[:, 0], X2_train[:, 1], c=y2_train, edgecolor='k', alpha=0.8, label="train")
        plt.scatter(X2_test[:, 0],  X2_test[:, 1],  c=y2_test,  marker='^', edgecolor='k', alpha=0.9, label="test")
        plt.xlabel(feature_names[0] + " (cm)")
        plt.ylabel(feature_names[1] + " (cm)")
        plt.title(f"kNN Decision Boundary (k={k})")
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, f"q8_knn_boundary_k{k}.png"), dpi=150)
        plt.close()

        return (
            accuracy_score(y2_train, knn.predict(X2_train)),
            accuracy_score(y2_test,  knn.predict(X2_test))
        )

    rows = []
    for k in [1, 3, 5, 10]:
        tr_acc, te_acc = plot_boundary(k)
        rows.append({"k": k, "train_accuracy": tr_acc, "test_accuracy": te_acc})

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "q8_knn_2feat_accuracies.csv"), index=False)
    print("[Q8] Decision boundaries saved -> figures/q8_knn_boundary_k*.png; accuracies -> outputs/q8_knn_2feat_accuracies.csv")

def q9_eval_knn5():
    knn5 = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
    y_pred = knn5.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    plt.figure()
    im = plt.imshow(cm, interpolation='nearest')
    plt.title("Confusion Matrix (kNN, k=5)")
    plt.colorbar(im)
    ticks = np.arange(len(target_names))
    plt.xticks(ticks, target_names, rotation=45)
    plt.yticks(ticks, target_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha='center', va='center')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "q9_confusion_matrix.png"), dpi=150)
    plt.close()

    rep_txt = classification_report(y_test, y_pred, target_names=target_names)
    with open(os.path.join(OUT_DIR, "q9_classification_report.txt"), "w") as f:
        f.write(rep_txt)
    report_df = pd.DataFrame(
        classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
    ).transpose()
    report_df.to_csv(os.path.join(OUT_DIR, "q9_classification_report.csv"))

    y_bin = label_binarize(y_test, classes=np.unique(y))
    y_prob = knn5.predict_proba(X_test)
    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(y_bin.shape[1]):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(y_bin.shape[1])]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(y_bin.shape[1]):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= y_bin.shape[1]
    macro_auc = auc(all_fpr, mean_tpr)

    plt.figure()
    for i in range(y_bin.shape[1]):
        plt.plot(fpr[i], tpr[i], label=f"{target_names[i]} AUC={roc_auc[i]:.3f}")
    plt.plot(all_fpr, mean_tpr, linestyle='--', label=f"Macro AUC={macro_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle=':')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC (kNN k=5)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "q9_roc_auc.png"), dpi=150)
    plt.close()

    print("[Q9] Confusion matrix/report/ROC saved -> figures/ and outputs/")

if __name__ == "__main__":
    q7_decision_trees()
    q8_knn_two_features()
    q9_eval_knn5()
    print("\nAll tasks done. See figures/ and outputs/.")

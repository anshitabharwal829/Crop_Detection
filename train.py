"""Train both models and print the comparison: python train.py"""
from ml import TASKS, train

if __name__ == "__main__":
    for task in TASKS:
        bundle = train(task)
        print(f"\n{task}: deployed {bundle['best']}")
        for s in bundle["scores"]:
            print(f"  {s['Model']:<14} accuracy={s['Accuracy']:.4f}  macro_f1={s['Macro F1']:.4f}")

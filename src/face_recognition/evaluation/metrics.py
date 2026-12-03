import numpy as np

def compute_accuracy(scores, labels, threshold):
    preds = scores > threshold
    return (preds == labels).mean()

import matplotlib.pyplot as plt


def plot_training_metrics(history):
    """Save accuracy and loss plots side by side."""
    # Read the metrics recorded for each epoch during training.
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    graph_range = range(1, len(acc) + 1)

    # Create one figure with two side-by-side plotting areas.
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(12, 5))

    # Compare training and validation accuracy on the left.
    ax_acc.plot(graph_range, acc, label="Training")
    ax_acc.plot(graph_range, val_acc, label="Validation")
    ax_acc.set_title("Training and Validation Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.legend(loc="lower right")

    # Compare training and validation loss on the right.
    ax_loss.plot(graph_range, loss, label="Training")
    ax_loss.plot(graph_range, val_loss, label="Validation")
    ax_loss.set_title("Training and Validation Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(loc="upper right")

    # Adjust spacing, save both plots together, and release the figure.
    fig.tight_layout()
    fig.savefig("training/visualization/training_metrics.png")
    plt.close(fig)

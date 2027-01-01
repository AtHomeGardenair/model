import matplotlib.pyplot as plt


def statistics(model, history):
    """
    Prints model statistics and compares validation vs training accuracy and loss
    """
    # Print a summary of the inputs/outputs at each layer
    model.summary()

    # Visualize accuracy and loss
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    graph_range = range(len(acc))
    print(acc)

    # Compare training accuracy with validation accuracy to see how well the model genralizes
    plt.figure(figsize=(8, 8))
    plt.subplot(1, 2, 1)
    plt.plot(graph_range, acc, label="Training Accuracy")
    plt.plot(graph_range, val_acc, label="Validation Accuracy")
    plt.legend(loc="lower right")
    plt.title("Training and Validation Accuracy")
    plt.savefig("training/visualization/accuracy.png")

    # Same with loss
    plt.figure(figsize=(8, 8))
    plt.subplot(1, 2, 1)
    plt.plot(graph_range, loss, label="Training Loss")
    plt.plot(graph_range, val_loss, label="Validation Loss")
    plt.legend(loc="upper right")
    plt.title("Training and Validation Loss")
    plt.savefig("training/visualization/loss.png")

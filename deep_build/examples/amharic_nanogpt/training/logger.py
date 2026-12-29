
import os
import csv


class Logger:
    def __init__(self, log_dir="logs", log_file="training.csv", sample_file="samples.txt"):
        os.makedirs(log_dir, exist_ok=True)

        self.log_path = os.path.join(log_dir, log_file)
        self.sample_path = os.path.join(log_dir, sample_file)

        file_exists = (
            os.path.exists(self.log_path)
            and os.path.getsize(self.log_path) > 0
        )

        self.file = open(
            self.log_path,
            mode="a",
            newline="",
            encoding="utf-8",
        )

        self.writer = csv.DictWriter(
            self.file,
            fieldnames=[
                "step",
                "train_loss",
                "val_loss",
                "learning_rate",
                "elapsed_seconds",
            ],
        )

        if not file_exists:
            self.writer.writeheader()
            self.file.flush()

    def log_step(self, step, loss, memory_usage):
        print(f"\nStep {step:5d} | Train Loss: {loss:.4f} | memory: {memory_usage}")



    def log_evaluation(
    self,
    step,
    metrics,
    learning_rate,
    elapsed_seconds,
    samples
):
        with open(self.sample_path, "a", encoding="utf-8") as file:
            file.write("=" * 72 + "\n")
            file.write(f"STEP: {step}\n")
            file.write(f"TRAIN LOSS: {metrics['train_loss']:.4f}\n")
            file.write(f"VAL LOSS: {metrics['val_loss']:.4f}\n")
            file.write("\nGENERATED SAMPLE:\n")
            file.write(samples)
            file.write("\n\n")

        train_loss = metrics["train_loss"]
        val_loss = metrics["val_loss"]

        print(
            f"step {step:5d} | "
            f"train: {train_loss:.4f} | "
            f"val: {val_loss:.4f} | "
            f"lr: {learning_rate:.2e} | "
            f"time: {elapsed_seconds:.1f}s"
        )

        self.writer.writerow({
            "step": step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": learning_rate,
            "elapsed_seconds": elapsed_seconds,
        })

        self.file.flush()

    def close(self):
        if not self.file.closed:
            self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

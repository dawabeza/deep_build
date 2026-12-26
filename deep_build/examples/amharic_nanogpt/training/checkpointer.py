import os
import pickle


class Checkpointer:
    def __init__(self, checkpoint_dir="checkpoints"):
        self.checkpoint_dir = checkpoint_dir
        self.best_val_loss = float("inf")

        os.makedirs(checkpoint_dir, exist_ok=True)

    def _save(self, checkpoint, filename):
        #here is the python's way of ensuring the atomicity
        path = os.path.join(self.checkpoint_dir, filename)
        temp_path = path + ".tmp"

        with open(temp_path, "wb") as file:
            pickle.dump(checkpoint, file)
            file.flush()
            os.fsync(file.fileno())

        os.replace(temp_path, path)

    def save(
        self,
        model,
        optimizer,
        train_loader,
        train_iterator,
        step,
        val_loss,
        config
    ):
        is_best = val_loss < self.best_val_loss

        if is_best:
            self.best_val_loss = val_loss

        checkpoint = {
            "step": step,
            "val_loss": val_loss,
            "best_val_loss": self.best_val_loss,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(
                model.named_parameters()
            ),
            "config": config,
            "loader" : train_loader.state_dict(),
            "iterator" : train_iterator.state_dict()
        }

        self._save(checkpoint, f"latest_{step}.pkl")

        if is_best:
            self._save(checkpoint, "best.pkl")

        return is_best

    def load(self, path, model, optimizer, train_loader, train_iterator):
        with open(path, "rb") as file:
            checkpoint = pickle.load(file)

        model.load_state_dict(checkpoint["model_state"])

        optimizer.load_state_dict(
            checkpoint["optimizer_state"],
            model.named_parameters()
        )

        train_loader.load_state_dict(checkpoint["loader"])
        train_iterator.load_state_dict(checkpoint["iterator"])

        self.best_val_loss = checkpoint["best_val_loss"]

        return {
            "step": checkpoint["step"],
            "val_loss": checkpoint["val_loss"],
            "best_val_loss": checkpoint["best_val_loss"],
            "config": checkpoint["config"]
        }

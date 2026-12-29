from deep_build.tensor  import Tensor
class Evaluator:
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        loss_fn,
        no_grad,
        eval_iters=50,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn
        self.no_grad = no_grad
        self.eval_iters = eval_iters
         # Create fixed validation batches once.
        self.fixed_val_batches = list(
            iter(val_loader)
        )[:eval_iters]

    def _estimate_loss(self, data_loader, batches=None):
        total_loss = 0.0
        total_tokens = 0
        iterator = iter(data_loader) if batches is None else iter(batches)

        for _ in range(self.eval_iters):
            try:
                X, Y = next(iterator)
                X, Y = Tensor(X), Tensor(Y)
            except StopIteration:
                # Start another pass through the DataLoader.
                iterator = iter(data_loader)
                X, Y = next(iterator)
                X, Y = Tensor(X), Tensor(Y)

            logits = self.model(X)
            loss = self.loss_fn(logits, Y)
            print(loss)
            num_tokens = Y.data.size
            #here we calculate the weighted mean of loss over all the tokens!

            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens
            
        return total_loss / total_tokens

    def estimate_loss(self):
        was_training = self.model.training

        self.model.eval()

        try:
            with self.no_grad():
                train_loss = self._estimate_loss(
                    self.train_loader
                )

                val_loss = self._estimate_loss(
                    self.val_loader,
                    batches=self.fixed_val_batches
                )

        finally:
            if was_training:
                self.model.train()
            else:
                self.model.eval()

        return {
            "train_loss":  train_loss,
            "val_loss": val_loss,
        }

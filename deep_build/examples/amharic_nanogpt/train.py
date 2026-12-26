import time
from deep_build.examples.amharic_nanogpt.training.logger import Logger
from deep_build.examples.amharic_nanogpt.training.checkpointer import Checkpointer
from deep_build.examples.amharic_nanogpt.training.evaluator import Evaluator
from deep_build.nn.loss import cross_entropy_loss
from deep_build.autograd import no_grad
from deep_build.tensor import Tensor

def train(
    model,
    optimizer,
    tokenizer,
    train_loader,
    eval_train_loader,
    train_iterator,
    val_loader,
    loss_fn,
    config,
    checkpoint_dir="checkpoints",
    log_dir="logs",
    resume_from=None,
):
    print('training started')
    evaluator = Evaluator(model, eval_train_loader, val_loader, loss_fn=loss_fn, no_grad=no_grad, eval_iters=config["train_config"].eval_iters)
    logger = Logger(log_dir=log_dir)
    checkpointer = Checkpointer(checkpoint_dir=checkpoint_dir)

    start_step = 0

    # Resume from an existing checkpoint if provided.
    if resume_from is not None:
        metadata = checkpointer.load(
            resume_from,
            model,
            optimizer,
            train_loader,
            train_iterator
        )

        start_step = metadata["step"] + 1

        print(f"Resuming training from step {start_step}")
        print(f"Best validation loss: {metadata['best_val_loss']:.4f}")

    # Track total training time.
    start_time = time.perf_counter()

    try:
        model.train()

        for step in range(start_step, config["train_config"].max_iters):

            # 1. Get the next batch.
            try:
                X, Y = next(train_iterator)
                X, Y = Tensor(X), Tensor(Y)
            except StopIteration:
                train_iterator = iter(train_loader)
                try:
                    X, Y = next(train_iterator)
                    X, Y = Tensor(X), Tensor(Y)
                except StopIteration:
                    raise ValueError("Training DataLoader is empty.")

            # 2. Forward pass.
            optimizer.zero_grad()

            logits = model(X)
            loss =  cross_entropy_loss(logits, Y)
            # 3. Backward pass.
            loss.backward()
            # 4. Update parameters.
            optimizer.step()

            current_step = step + 1
            # 5. Log training loss periodically.
            if current_step % config["train_config"].log_interval == 0:
                logger.log_step(
                    current_step,
                    loss.item()
                )


            # 6. Evaluate periodically, and always at the final step.
            should_evaluate = (
                current_step % config["train_config"].eval_interval == 0
                or current_step == config["train_config"].max_iters
            )

            if should_evaluate:
                metrics = evaluator.estimate_loss()

                elapsed_seconds = time.perf_counter() - start_time

                learning_rate = optimizer.param_groups[0]["lr"]

                # 7. Save checkpoint.
                is_best = checkpointer.save(
                    model=model,
                    optimizer=optimizer,
                    train_loader=train_loader,
                    train_iterator=train_iterator,
                    step=current_step,
                    val_loss=metrics["val_loss"],
                    config=config
                )

                tokens = tokenizer.encode("<end>")
                samples = tokenizer.decode(model.generate(tokens, max_tokens=config["train_config"].sample_tokens_len).data[0].tolist())

                # 8. Log evaluation metrics.
                logger.log_evaluation(
                    current_step,
                    metrics,
                    learning_rate,
                    elapsed_seconds,
                    samples
                )

                if is_best:
                    print("New best model saved!")

    finally:
        logger.close()

    print("\nTraining completed.")

    return model

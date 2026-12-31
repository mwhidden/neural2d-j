package neural2d;

/**
 * The reason why training ended.
 */
public enum TrainingResult
{
    SOLVED("Solved!"),
    PASS_LIMIT("Error threshold not reached within the allowed number of passes."),
    STOPPED("Training was interrupted."),
    DIVERGED("Training diverged. Try a smaller eta or alpha.");

    private final String message;

    private TrainingResult(String message)
    {
        this.message = message;
    }

    public String getMessage()
    {
        return message;
    }
}

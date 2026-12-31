package neural2d;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import neural2d.config.SampleConfig;

/**
 * <p>
 * Copyright (c) 2015 Michael C. Whidden
 *
 * @author Michael C. Whidden
 */
public class SampleSet
{

    private List<Sample> samples = new ArrayList<>();
    private final List<Sample> testSamples = new ArrayList<>();

    /**
     * Get the value of samples
     *
     * @return the value of samples
     */
    public List<Sample> getSamples()
    {
        return samples;
    }

    /**
     * @return the samples that were held back by holdBack()
     */
    public List<Sample> getTestSamples()
    {
        return testSamples;
    }

    /**
     * Move a random selection of the samples to the test samples, which are
     * used to measure the net but never to train it. The other samples stay in
     * their original order.
     * @param fraction the part of the samples to hold back, [0.0..1.0)
     * @param random
     */
    public void holdBack(double fraction, Random random)
    {
        samples.addAll(testSamples);
        testSamples.clear();
        if(fraction <= 0.0){
            return;
        }
        int count = (int)Math.max(1, Math.round(samples.size() * fraction));
        if(count >= samples.size()){
            throw new IllegalArgumentException("There are too few samples to hold back a fraction of " + fraction + ".");
        }
        List<Sample> shuffled = new ArrayList<>(samples);
        Collections.shuffle(shuffled, random);
        testSamples.addAll(shuffled.subList(0, count));
        samples.removeAll(testSamples);
    }

    public void loadSamples(SampleConfig config)
    {
        samples.addAll(config.getSamples());

        Neural2D.LOG.info(samples.size() + " samples initialized");
    }

    // Randomize the order of the samples container.
    //
    public void shuffle(Random random)
    {
        Collections.shuffle(samples, random);
    }

    // By clearing the cache, future image access will cause the pixel data to
    // be re-read and converted by whatever color conversion is in effect then.
    public void clearCache()
    {
        for (Sample s : samples) {
            s.clearCache();
        }
    }

    public SampleSet()
    {
        samples = new ArrayList<>();
    }

}

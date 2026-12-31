# neural2d-j
A neural net simulator in Java. The core logic of the neural net is based on neural2d, the work of David R. Miller (see https://github.com/davidrmiller/neural2d).


See [BUILDING.md](BUILDING.md) for how to compile and run it in detail, and [TUTORIAL.md](TUTORIAL.md) to learn how neural nets work with it.

## Build
Requires Maven and a JDK, version 8 to 25.

    mvn package

## Try it
    CP=neural2d-j/target/neural2d-j-0.1.0.1-SNAPSHOT.jar:jgl/target/jgl-2.4b4.jar
    java -cp $CP neural2d.Neural2D train examples/xor-net.xml examples/xor-samples.xml xor-trained.xml
    java -cp $CP neural2d.Neural2D validate xor-trained.xml examples/xor-samples.xml
    java -cp $CP neural2d.Neural2D run xor-trained.xml examples/xor-samples.xml

`examples/digits-*.xml` is a larger net that classifies 7x5 pixel digits. Use `--force` to overwrite a trained net.

## See it
    java -cp $CP neural2d.Neural2D --model run xor-trained.xml examples/xor-samples.xml
    java -cp $CP neural2d.Neural2D --plot --force train examples/xor-net.xml examples/xor-samples.xml xor-trained.xml

`--model` shows the layers, neurons and connections of a net as a rotating 3D model. `--plot` shows the output for all inputs from -1 to 1, and follows the training. It needs a net with one or two inputs and one output. Both work in every mode, and stay on the screen until you press Enter.

## Watch it learn
    java -cp $CP neural2d.Neural2D train examples/noisy-digits-net.xml examples/noisy-digits-samples.xml noisy-trained.xml --log noisy.csv

This holds back a quarter of the samples and logs the error after each pass, on the samples it trains with and on those it has never seen. Plot the columns of `noisy.csv` to compare them. Then change one setting and train again: the example has a fixed `<seed>`, so any difference is due to your change.

These `<trainingParams>` control a training run:

* `maxPasses`: give up after this many passes through the samples. The default, 0, is no limit.
* `testFraction`: the part of the samples to hold back, such as 0.25. The default is 0. `validate` measures every sample in the file it's given, including those that were trained with.
* `seed`: makes a run repeatable. The `--seed` option overrides it. Without either, each run differs, and prints the seed it used.

If the net reaches `errorThreshold`, those weights are saved. If it reaches `maxPasses`, diverges, or is interrupted with Ctrl-C, the weights of its best pass are saved: the one with the lowest error on the held back samples, or on the training samples if there are none. While training, the best weights are also saved about every 30 seconds.

The errors in the log don't include the `lambda` term, but `errorThreshold` applies to the training error with that term.

## Configuration notes
* Sizes and radii are always `rows x columns`. A `<radius>` of `1x2` reaches 1 row up and down, and 2 columns left and right.
* Each layer names the layers that feed into it, with one or more `<from>` elements. The layers can be in any order in the file, but can't form a cycle.
* A `<convolve rows="3" cols="3">` layer applies a fixed matrix; its weights are not trained.
* An `<input>` sample may be an image: `<img src="file:///path/to/image.bmp"/>` (uncompressed, 24 bits per pixel).
* Training stops when the average error over all training samples is below `errorThreshold`. `validate` uses the same test.
* If training stalls, lower `eta`: 0.01 is a good start, and layers with hundreds of neurons need less. After each pass, `eta` is raised if the error fell and lowered if it rose. Set `dynamicEta` to `false` to keep it fixed.

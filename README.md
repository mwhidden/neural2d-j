# neural2d-j
A neural net simulator in Java. The core logic of the neural net is based on neural2d, the work of David R. Miller (see https://github.com/davidrmiller/neural2d).


## Build
Requires JDK 8 or later and Maven.

    mvn package

## Try it
    JAR=neural2d-j/target/neural2d-j-0.0.0.1-SNAPSHOT.jar
    java -cp $JAR neural2d.Neural2DJ train examples/xor-net.xml examples/xor-samples.xml xor-trained.xml
    java -cp $JAR neural2d.Neural2DJ validate xor-trained.xml examples/xor-samples.xml
    java -cp $JAR neural2d.Neural2DJ run xor-trained.xml examples/xor-samples.xml

`examples/digits-*.xml` is a larger net that classifies 7x5 pixel digits. Use `--force` to overwrite a trained net.

## Configuration notes
* Sizes are `rows x columns`, but a `radius` is `columns x rows`.
* Layers must form a single chain. Each names the layer before it with `<from>`.
* A `<convolve rows="3" cols="3">` layer applies a fixed matrix; its weights are not trained.
* An `<input>` sample may be an image: `<img src="file:///path/to/image.bmp"/>` (uncompressed, 24 bits per pixel).
* Training stops when the average error over all samples is below `errorThreshold`. `validate` uses the same test.
* If training stalls, lower `eta`: 0.01 is a good start, and layers with hundreds of neurons need less. `dynamicEta` raises it again when that helps.

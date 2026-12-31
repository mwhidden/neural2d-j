# Compiling and running neural2d-j

Run all commands from the top directory of the project, where this file is.

## What you need

* A JDK, version 8 or later. Check with `javac -version`. A JRE is not enough. The project has been tested with JDK 17.
* Maven 3, for the normal build. Check with `mvn -version`. The first build downloads plugins, so it needs an internet connection.

## Compile

    mvn package

This compiles the program, runs the tests, and creates:

| File | Contents |
|---|---|
| `neural2d-j/target/neural2d-j-0.0.0.1-SNAPSHOT.jar` | the program |
| `neural2d-j-dist/target/neural2d-j-dist-0.0.0.1-SNAPSHOT-lib.tar.gz` | the same jar, packed for distribution |

Other useful commands:

    mvn test                                      # only compile and run the tests
    mvn test -pl neural2d-j -Dtest=NetTest        # run one test class
    mvn package -DskipTests                       # build without running the tests
    mvn clean                                     # delete everything that was built

### Without Maven

The program uses nothing but the JDK, so this works too (but doesn't run the tests):

    mkdir -p neural2d-j/target/classes
    javac -d neural2d-j/target/classes $(find neural2d-j/src/main/java -name '*.java')

Then use `neural2d-j/target/classes` instead of the jar in the commands below.

## Run

The program has three modes. To keep the commands short, first set:

    JAR=neural2d-j/target/neural2d-j-0.0.0.1-SNAPSHOT.jar

### Train a net

    java -cp $JAR neural2d.Neural2DJ train <net> <samples> <trained net> [--log <file>] [--force]

    java -cp $JAR neural2d.Neural2DJ train examples/xor-net.xml examples/xor-samples.xml xor-trained.xml

* The trained net is a copy of the net with its weights added.
* `--log` writes the error after each pass to a CSV file.
* `--force` (or `-f`) overwrites the output files if they exist.
* Ctrl-C ends training early and saves the best weights so far.

### Check a trained net

    java -cp $JAR neural2d.Neural2DJ validate xor-trained.xml examples/xor-samples.xml

This compares the outputs with the targets in the sample file. It succeeds if the average error is within the net's `errorThreshold`. The result is printed; the exit code doesn't show it.

### Use a trained net

    java -cp $JAR neural2d.Neural2DJ run xor-trained.xml examples/xor-samples.xml

This prints the outputs for each sample. The samples don't need targets. Use `-` as the file name to read the samples from standard input.

## Input files

There are complete examples in `examples/`. A net file has a `<topology>` with the layers, and `<trainingParams>`. A sample file has the sizes of the input and the target, and the samples. The [README](README.md) describes the details, and the [tutorial](TUTORIAL.md) shows how to use them.

## When something goes wrong

| Message | What to do |
|---|---|
| `Could not find or load main class neural2d.Neural2DJ` | Build first, and check that `$JAR` is set in this terminal. |
| `Output file for trained NOM exists` | Choose another name or add `--force`. "NOM" is the program's name for a net file. |
| `Sample input size 1x2 does not match the size of the input layer, 2x1.` | Sizes are rows x columns, and must be the same in both files. |
| `The layers must form a single chain` | Each layer's `<from>` must name the layer just before it. |
| `Error threshold not reached within the allowed number of passes.` | Raise `maxPasses`, or see exercises 3 to 5 of the tutorial. |
| `Training diverged.` | Use a smaller `eta`. |
| It never stops | Press Ctrl-C, and set `maxPasses`. |

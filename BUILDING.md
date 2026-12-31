# Compiling and running neural2d-j

Run all commands from the top directory of the project, where this file is.

## What you need

* A JDK, version 8 to 25. Later versions lack the `java.applet` package, which the graphics library needs. Check with `javac -version`. A JRE is not enough. The project has been tested with JDK 17.
* Maven 3, for the normal build. Check with `mvn -version`. The first build downloads plugins, so it needs an internet connection.

## Compile

    mvn package

This compiles the program, runs the tests, and creates:

| File | Contents |
|---|---|
| `neural2d-j/target/neural2d-j-0.1.0.1-SNAPSHOT.jar` | the program |
| `jgl/target/jgl-2.4b4.jar` | jGL, the graphics library that the program uses |
| `neural2d-j-dist/target/neural2d-j-dist-0.1.0.1-SNAPSHOT-lib.tar.gz` | both jars and a script for Windows, packed for distribution |

Other useful commands:

    mvn test                                      # only compile and run the tests
    mvn test -pl neural2d-j -am -Dtest=TrainingTest -DfailIfNoTests=false    # run one test class
    mvn package -DskipTests                       # build without running the tests
    mvn clean                                     # delete everything that was built

### Without Maven

The program and jGL use nothing but the JDK, so this works too (but doesn't run the tests):

    mkdir -p neural2d-j/target/classes
    javac -d neural2d-j/target/classes $(find jgl/src/main/java neural2d-j/src/main/java -name '*.java' -not -path '*glut-test*')

Then use `CP=neural2d-j/target/classes` in the commands below.

## Run

The program has three modes. To keep the commands short, first set:

    CP=neural2d-j/target/neural2d-j-0.1.0.1-SNAPSHOT.jar:jgl/target/jgl-2.4b4.jar

On Windows, use `;` instead of `:`.

### Train a net

    java -cp $CP neural2d.Neural2D train <net> <samples> <trained net> [options]

    java -cp $CP neural2d.Neural2D train examples/xor-net.xml examples/xor-samples.txt xor-trained.xml

* The trained net is a copy of the net file with its weights added.
* `--log <file>` (or `-l <file>`) writes the error after each pass to a CSV file.
* `--force` (or `-f`) overwrites the output files if they exist.
* `--seed <number>` (or `-s <number>`) makes the run repeatable.
* Ctrl-C ends training early and saves the best weights so far.

### Check a trained net

    java -cp $CP neural2d.Neural2D validate xor-trained.xml examples/xor-samples.txt

This compares the outputs with the targets in the sample file. It succeeds if the average error is within the net's `errorThreshold`. The result is printed; the exit code doesn't show it.

### Use a trained net

    java -cp $CP neural2d.Neural2D run xor-trained.xml examples/xor-samples.txt

This prints the outputs for each sample. The samples don't need targets, so a line can be just `-1 1`. Use `-` as the file name to read the samples from standard input.

### Options for all modes

| Option | Effect |
|---|---|
| `--model`, `-m` | show the net as a rotating 3D model |
| `--plot`, `-p` | plot the output of the net; needs one or two inputs and one output |
| `--verbose`, `-v` | print much more |
| `--help`, `-h` | list the options |

`--model` and `--plot` need a screen. The window stays until you press Enter in the terminal.

The program prints its results as log messages, on standard error. To save them, add `2> results.txt`.

## Input files

There are complete examples in `examples/`. A net file has a `<topology>` with the layers, and `<trainingParams>`. A sample file is plain text, with the inputs and targets of each sample. The [README](README.md) describes the details, and the [tutorial](TUTORIAL.md) shows how to use them.

## When something goes wrong

| Message | What to do |
|---|---|
| `Could not find or load main class neural2d.Neural2D` | Build first, and check that `$CP` is set in this terminal. |
| `Output file for trained NOM exists` | Choose another name or add `--force`. "NOM" is the program's name for a net file. |
| `The sample at line 3 has 1 input values, but the net needs 2 (1x2).` | Check that line. If all samples are like that, the `<size>` of the input layer is wrong. Sizes are rows x columns. |
| `Network topology has a cycle.` | The `<from>` elements must not lead from a layer back to itself. |
| `Error threshold not reached within the allowed number of passes.` | Raise `maxPasses`, or see exercises 3 to 5 of the tutorial. |
| `Training diverged.` | Use a smaller `eta`. |
| `There is no screen` | `--model` and `--plot` can't work here, for example over a plain `ssh` connection. |
| It never stops | Press Ctrl-C, and set `maxPasses`. |

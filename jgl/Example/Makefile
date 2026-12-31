# Makefile for jGL Examples

# jGL 3D Graphics Library for Java
# Version:  2.4
# Copyright (C) 1996-2001  Robin Bing-Yu Chen

### Local Setting ###

LOCALCLASSPATH = ../../neural2d-j/target/classes/

# LOCALCLASSPATH = jgl.jar:$(CLASSPATH)

BACKUPDIR = Example_BAK

FILES = bezcurve bezmesh bezsurf checker clip colormat cube doublebuffer \
	light lines list material mipmap model movelight pickdepth \
	picksquare planet polys robot select simple smooth stroke surface \
	tea teapots texgen texturesurf
# drawf

### RULES ###

.SUFFIXES: .java

.java:
	@echo "Compile" $< "and Convert" $*.html
	@$(JAVAC) $(FLAGS) -classpath $(LOCALCLASSPATH) $<
	@$(CP) $*.html $*-pi.html
	#@$(HTMLCONV) $*-pi.html
	@cd .. ; $(RM) $(BACKUPDIR)

### TARGETS ###

all:	jgl.jar $(FILES)
	@echo "Compile Examples of jGL ok."

jgl.jar:
	@echo jgl
	#@cd ..; $(MAKE) update

clean:
	@$(RM) jgl.jar
	@$(RM) *.class core
	@$(RM) *-pi.html

include Make-config

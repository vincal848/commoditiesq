# On Windows run this with mingw32-make (WinLibs GCC); elsewhere plain make.
CC = gcc
CFLAGS = -O2 -std=c11 -Wall -Wextra -Werror

ifeq ($(OS),Windows_NT)
  LIB = commoditiesq/cq.dll
  PY = python
else
  LIB = commoditiesq/libcq.so
  CFLAGS += -fPIC
  PY = python3
endif

lib: $(LIB)

$(LIB): src/cq.c src/cq.h
	$(CC) $(CFLAGS) -shared -o $@ src/cq.c

test: lib
	$(PY) tests/test_schwartz_smith.py

clean:
	$(RM) $(LIB)

.PHONY: lib test clean

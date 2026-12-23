CFLAGS ?= -std=c11 -O1 -g -Wall -Wextra -Wno-missing-field-initializers
bvh_dump: bvh_dump.c
	$(CC) $(CFLAGS) -o $@ $< -lvulkan
clean:
	rm -f bvh_dump
.PHONY: clean

NEMO_PREFIX ?= $(HOME)/.local/share/nemo-speech
CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra
CPPFLAGS += -I$(NEMO_PREFIX)/include
LDFLAGS += -L$(NEMO_PREFIX)/lib -Wl,-rpath,$(NEMO_PREFIX)/lib
LDLIBS += -lnemo_speech_asr_c -lm -pthread

nemo-diar-helper: main.c
	$(CC) $(CFLAGS) $(CPPFLAGS) main.c $(LDFLAGS) $(LDLIBS) -o $@

clean:
	rm -f nemo-diar-helper

.PHONY: clean

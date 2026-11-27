// SPDX-License-Identifier: Apache-2.0
// Streaming speaker diarization helper built on the NeMo-Speech C ABI.
//
// Reads raw little-endian float32 mono 16 kHz PCM from stdin, pushes it into a
// stateful diarization stream, and prints JSONL snapshots to stdout:
//   {"type":"ready","speakers":8,"frame_seconds":0.01}
//   {"type":"diar","final":false,"segments":[{"start":0.15,"end":9.37,"speaker":1}, ...]}
//
// Usage:
//   nemo-diar-helper --model Nemotron-3-Diarization.q8_0.gguf [--gpu 0]
//                    [--preset v3-streaming] [--emit-ms 500]

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "nemo_speech/diar.h"

#define SAMPLE_RATE 16000
#define PUSH_SAMPLES (SAMPLE_RATE * 160 / 1000) /* 160 ms, as in diarize_file.cpp */

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void emit_error(const char *message) {
    printf("{\"type\":\"error\",\"message\":\"%s\"}\n", message ? message : "unknown");
    fflush(stdout);
    fprintf(stderr, "[nemo-diar-helper] %s\n", message ? message : "unknown");
}

static void emit_segments(nemo_speech_diar_stream *stream, int final) {
    size_t count = 0;
    if (nemo_speech_diar_segments(stream, NULL, NULL, 0, &count) != NEMO_SPEECH_ASR_OK) {
        emit_error(nemo_speech_asr_last_error());
        return;
    }

    nemo_speech_diar_segment *segments = NULL;
    if (count > 0) {
        segments = (nemo_speech_diar_segment *)calloc(count, sizeof(*segments));
        if (!segments) {
            emit_error("out of memory");
            return;
        }
        if (nemo_speech_diar_segments(stream, NULL, segments, count, &count) != NEMO_SPEECH_ASR_OK) {
            emit_error(nemo_speech_asr_last_error());
            free(segments);
            return;
        }
    }

    printf("{\"type\":\"diar\",\"final\":%s,\"segments\":[", final ? "true" : "false");
    for (size_t i = 0; i < count; i++) {
        printf("%s{\"start\":%.3f,\"end\":%.3f,\"speaker\":%d}",
               i == 0 ? "" : ",",
               segments[i].start_time,
               segments[i].end_time,
               segments[i].speaker);
    }
    printf("]}\n");
    fflush(stdout);
    free(segments);
}

static void usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s --model <sortformer.gguf> [--gpu N] [--preset NAME] [--emit-ms MS]\n"
            "  stdin:  raw float32 little-endian mono 16 kHz PCM\n"
            "  stdout: JSONL diarization snapshots\n",
            argv0);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *preset = NULL;
    int gpu = 0;
    int emit_ms = 500;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) {
            gpu = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--preset") == 0 && i + 1 < argc) {
            preset = argv[++i];
        } else if (strcmp(argv[i], "--emit-ms") == 0 && i + 1 < argc) {
            emit_ms = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "[nemo-diar-helper] unknown argument: %s\n", argv[i]);
            usage(argv[0]);
            return 2;
        }
    }

    if (!model_path) {
        usage(argv[0]);
        return 2;
    }
    if (emit_ms < 100) {
        emit_ms = 100;
    }

    nemo_speech_diar_model_config cfg = {0};
    cfg.size = sizeof(cfg);
    cfg.model_path = model_path;
    cfg.gpu = gpu;
    cfg.preset = preset;

    nemo_speech_diar_model *model = NULL;
    if (nemo_speech_diar_create(&cfg, &model) != NEMO_SPEECH_ASR_OK) {
        emit_error(nemo_speech_asr_last_error());
        return 1;
    }

    nemo_speech_diar_stream *stream = NULL;
    if (nemo_speech_diar_stream_open(model, &stream) != NEMO_SPEECH_ASR_OK) {
        emit_error(nemo_speech_asr_last_error());
        nemo_speech_diar_destroy(model);
        return 1;
    }

    printf("{\"type\":\"ready\",\"speakers\":%d,\"frame_seconds\":%.6f}\n",
           nemo_speech_diar_num_speakers(model),
           nemo_speech_diar_seconds_per_frame(model));
    fflush(stdout);

    float buffer[PUSH_SAMPLES];
    double last_emit = now_ms();
    int had_audio = 0;

    for (;;) {
        size_t got = fread(buffer, sizeof(float), PUSH_SAMPLES, stdin);
        if (got == 0) {
            break;
        }
        had_audio = 1;

        if (nemo_speech_diar_stream_push_f32(stream, buffer, got, SAMPLE_RATE) != NEMO_SPEECH_ASR_OK) {
            emit_error(nemo_speech_asr_last_error());
            break;
        }

        double t = now_ms();
        if (t - last_emit >= (double)emit_ms) {
            emit_segments(stream, 0);
            last_emit = t;
        }
    }

    if (ferror(stdin)) {
        emit_error("failed to read stdin");
    }

    if (nemo_speech_diar_stream_finish(stream) == NEMO_SPEECH_ASR_OK) {
        emit_segments(stream, 1);
    } else {
        emit_error(nemo_speech_asr_last_error());
    }

    nemo_speech_diar_stream_close(stream);
    nemo_speech_diar_destroy(model);

    if (!had_audio) {
        fprintf(stderr, "[nemo-diar-helper] no audio received\n");
    }
    return 0;
}

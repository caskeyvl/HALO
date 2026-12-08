// HALO knock node: ESP32 (classic or S3) + INMP441 I2S mic.
// Listens for knocks (2+ sharp transients within KNOCK_WINDOW_MS) and POSTs them to the HALO Pi:
//   POST http://<pi>:<port>/knock          (JSON: onsets, peak dB, noise dB)
//   POST http://<pi>:<port>/clip           (1.5 s WAV around the knock, if SEND_CLIPS; builds a knock dataset)
// With VOICE_ENABLED it also detects speech (sustained sound, unlike a knock's sharp spike) and streams it, raw
// 16 kHz int16 PCM after a "HALO" header, over TCP to <pi>:SPEECH_PORT until the speaker stops. Knocks are
// suppressed while someone is talking.
// Settings come from config.h, which scripts/flash_knock.sh generates from .env. Serial monitor at 115200 shows levels.
#include <ESP_I2S.h>
#include <HTTPClient.h>
#include <WiFi.h>

#include "config.h"

// ── audio ───────────────────────────────────────────────────────────────────────
constexpr int RATE = 16000;
constexpr int FRAME = 160;                    // 10 ms frames
constexpr int CLIP_SAMPLES = RATE * 3 / 2;    // 1.5 s ring buffer for clips
I2SClass i2s;
int32_t raw[FRAME];
int16_t *ring;                                // CLIP_SAMPLES, on the heap (classic ESP32 has little static DRAM)
int ringPos = 0;

// ── detector state ──────────────────────────────────────────────────────────────
float hpX = 0, hpY = 0;          // one-pole high-pass (removes DC + rumble)
float noise = 1e4;               // running noise-floor energy
float prevE = 0;
uint32_t onsets[8];              // recent onset times (ms)
int nOnsets = 0;
uint32_t lastOnset = 0, lastEvent = 0, lastPrint = 0;
float peakSincePrint = 0;

// speech state
float smooth = 0;                // ~50 ms smoothed energy
uint32_t loudSince = 0, quietSince = 0, speechStart = 0;
bool talking = false;
WiFiClient speech;

float toDb(float e) { return 10.0f * log10f(e + 1.0f); }

void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);          // modem sleep adds latency and can miss packets from the Pi
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.printf("WiFi: connecting to %s", WIFI_SSID);
  for (int i = 0; i < 40 && WiFi.status() != WL_CONNECTED; i++) { delay(250); Serial.print("."); }
  Serial.printf(WiFi.status() == WL_CONNECTED ? " ok, ip %s\n" : " FAILED (%s)\n", WiFi.localIP().toString().c_str());
}

void postKnock(int n, float peakDb, float noiseDb) {
  if (WiFi.status() != WL_CONNECTED) connectWifi();
  HTTPClient http;
  http.begin(String("http://") + HALO_HOST + ":" + HALO_PORT + "/knock");
  http.addHeader("Content-Type", "application/json");
  char body[96];
  snprintf(body, sizeof body, "{\"onsets\":%d,\"peak_db\":%.1f,\"noise_db\":%.1f}", n, peakDb, noiseDb);
  int code = http.POST(body);
  http.end();
  Serial.printf("KNOCK x%d (peak %.1f dB, noise %.1f dB) -> HALO %d\n", n, peakDb, noiseDb, code);
}

void postClip() {
  // Unroll the ring buffer into a WAV (16 kHz, mono, 16-bit) and send it.
  const size_t wavLen = 44 + CLIP_SAMPLES * 2;
  uint8_t *wav = (uint8_t *)malloc(wavLen);
  if (!wav) { Serial.println("  clip skipped: out of memory"); return; }
  uint32_t dataLen = CLIP_SAMPLES * 2, riffLen = 36 + dataLen, byteRate = RATE * 2, rate = RATE;
  uint16_t pcm = 1, ch = 1, align = 2, bits = 16;
  uint32_t fmtLen = 16;
  uint8_t *p = wav;
  auto put = [&](const void *d, size_t n) { memcpy(p, d, n); p += n; };
  put("RIFF", 4); put(&riffLen, 4); put("WAVEfmt ", 8); put(&fmtLen, 4); put(&pcm, 2); put(&ch, 2);
  put(&rate, 4); put(&byteRate, 4); put(&align, 2); put(&bits, 2); put("data", 4); put(&dataLen, 4);
  for (int i = 0; i < CLIP_SAMPLES; i++) put(&ring[(ringPos + i) % CLIP_SAMPLES], 2);

  HTTPClient http;
  http.begin(String("http://") + HALO_HOST + ":" + HALO_PORT + "/clip");
  http.addHeader("Content-Type", "audio/wav");
  int code = http.POST(wav, wavLen);
  http.end();
  free(wav);
  Serial.printf("  clip -> HALO %d\n", code);
}

// Speech: smoothed energy above SPEECH_RATIO × noise and MIN_SPEECH_DB for SPEECH_START_MS starts a stream
// (with 0.5 s of pre-roll from the ring buffer); SPEECH_END_MS of quiet, or SPEECH_MAX_MS total, ends it.
void voice(float e, uint32_t now) {
  smooth = 0.8f * smooth + 0.2f * e;
  bool loud = smooth > SPEECH_RATIO * noise && toDb(smooth) > MIN_SPEECH_DB;
  if (loud) { if (!loudSince) loudSince = now; quietSince = 0; }
  else { loudSince = 0; if (!quietSince) quietSince = now; }

  if (!talking && loudSince && now - loudSince >= SPEECH_START_MS) {
    if (WiFi.status() != WL_CONNECTED) connectWifi();
    if (speech.connect(HALO_HOST, SPEECH_PORT, 1000)) {
      talking = true;
      speechStart = now;
      speech.setNoDelay(true);
      speech.write((const uint8_t *)"HALO", 4);
      const int pre = RATE / 2 + RATE * SPEECH_START_MS / 1000;   // pre-roll: catch the start of the word
      int start = (ringPos - pre + CLIP_SAMPLES) % CLIP_SAMPLES;
      for (int i = 0; i < pre; i += FRAME) {
        int16_t buf[FRAME];
        for (int j = 0; j < FRAME; j++) buf[j] = ring[(start + i + j) % CLIP_SAMPLES];
        speech.write((const uint8_t *)buf, sizeof buf);
      }
      Serial.println("SPEECH start");
    } else {
      loudSince = now;  // server not listening; retry later rather than every frame
    }
  } else if (talking) {
    // newest frame = the last FRAME samples written to the ring
    int16_t buf[FRAME];
    int start = (ringPos - FRAME + CLIP_SAMPLES) % CLIP_SAMPLES;
    for (int j = 0; j < FRAME; j++) buf[j] = ring[(start + j) % CLIP_SAMPLES];
    bool ok = speech.write((const uint8_t *)buf, sizeof buf) == sizeof buf;
    if (!ok || (quietSince && now - quietSince >= SPEECH_END_MS) || now - speechStart >= SPEECH_MAX_MS) {
      speech.stop();
      talking = false;
      loudSince = 0;
      Serial.printf("SPEECH end (%.1f s)%s\n", (now - speechStart) / 1000.0f, ok ? "" : " [send failed]");
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(500);
  ring = (int16_t *)calloc(CLIP_SAMPLES, sizeof(int16_t));
  if (!ring) { Serial.println("out of memory"); while (true) delay(1000); }
  i2s.setPins(PIN_SCK, PIN_WS, -1, PIN_SD);
  if (!i2s.begin(I2S_MODE_STD, RATE, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT)) {
    Serial.println("I2S init failed: check wiring");
    while (true) delay(1000);
  }
  connectWifi();
  Serial.printf("HALO knock node -> http://%s:%d  (threshold x%.0f, min %.0f dB)\n", HALO_HOST, HALO_PORT,
                ONSET_RATIO, MIN_ONSET_DB);
}

// Don't give up if WiFi wasn't there at boot or drops later: retry every 10 s without blocking the mic.
void wifiWatchdog() {
  static bool wasUp = false;
  static uint32_t lastTry = 0;
  bool up = WiFi.status() == WL_CONNECTED;
  if (up && !wasUp) Serial.printf("WiFi: connected, ip %s\n", WiFi.localIP().toString().c_str());
  if (!up && millis() - lastTry > 10000) {
    lastTry = millis();
    Serial.println("WiFi: not connected, retrying");
    WiFi.disconnect();
    WiFi.begin(WIFI_SSID, WIFI_PASS);
  }
  wasUp = up;
}

void loop() {
  wifiWatchdog();
  size_t got = i2s.readBytes((char *)raw, sizeof raw);
  int n = got / sizeof(int32_t);
  if (n == 0) return;

  float e = 0;
  for (int i = 0; i < n; i++) {
    float x = (float)(raw[i] >> 14);                 // INMP441: 24-bit left-justified in 32
    hpY = 0.97f * (hpY + x - hpX);                     // high-pass ~80 Hz
    hpX = x;
    e += hpY * hpY;
    ring[ringPos] = (int16_t)constrain(hpY, -32768.0f, 32767.0f);
    ringPos = (ringPos + 1) % CLIP_SAMPLES;
  }
  e /= n;
  uint32_t now = millis();
  peakSincePrint = max(peakSincePrint, e);

  if (VOICE_ENABLED) voice(e, now);

  // Onset = sudden jump well above the noise floor (knocks are sharp; speech/TV rise slowly).
  bool onset = e > ONSET_RATIO * noise && toDb(e) > MIN_ONSET_DB && e > 3.0f * prevE &&
               now - lastOnset > ONSET_REFRACTORY_MS;
  if (onset) {
    lastOnset = now;
    if (nOnsets < 8) onsets[nOnsets++] = now;
  } else if (e < 4.0f * noise) {
    noise = 0.995f * noise + 0.005f * e;               // adapt floor only on quiet-ish frames
  }
  prevE = e;

  // Drop onsets older than the window; 2+ inside it = a knock.
  int k = 0;
  for (int i = 0; i < nOnsets; i++) if (now - onsets[i] <= KNOCK_WINDOW_MS) onsets[k++] = onsets[i];
  nOnsets = k;
  if (talking) nOnsets = 0;                          // syllables aren't knocks
  if (nOnsets >= MIN_KNOCKS && now - lastOnset > 250 && now - lastEvent > EVENT_COOLDOWN_MS) {
    lastEvent = now;
    int count = nOnsets;
    nOnsets = 0;
    postKnock(count, toDb(peakSincePrint), toDb(noise));
    if (SEND_CLIPS) postClip();
  }

  if (now - lastPrint > 1000) {                       // tuning aid
    Serial.printf("noise %5.1f dB   peak %5.1f dB\n", toDb(noise), toDb(peakSincePrint));
    lastPrint = now;
    peakSincePrint = 0;
  }
}

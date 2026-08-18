#include <ESP32Servo.h>
#include <string.h>
#include <stdlib.h>

// Safe GPIOs on ESP32 DevKit V1 (avoid GPIO 6-11: internal flash;
// avoid 34-39 for outputs: input-only).
static const int PAN_SERVO_PIN = 19;   // X axis (Horizontal - GPIO 19)
static const int TILT_SERVO_PIN = 18;  // Y axis (Vertical - GPIO 18)
static const int BUZZER_PIN = 21;

static const int SERVO_MIN = 0;
static const int SERVO_MAX = 180;
static const int HOME_X = 90;
static const int HOME_Y = 90;
static const unsigned int BUZZER_FREQUENCY = 2000;

static const int BUZZER_LEDC_RES_BITS = 8; // 8-bit duty resolution

Servo panServo;   // X
Servo tiltServo;  // Y

int currentX = HOME_X;
int currentY = HOME_Y;
bool buzzerOn = false;

static void buzzerTone(unsigned int freq) {
  ledcWriteTone(BUZZER_PIN, freq);
}

static void buzzerOff() {
  ledcWriteTone(BUZZER_PIN, 0);
  digitalWrite(BUZZER_PIN, LOW);
}

static void applyOutputs(int x, int y, bool buzzerState) {
  currentX = constrain(x, SERVO_MIN, SERVO_MAX);
  currentY = constrain(y, SERVO_MIN, SERVO_MAX);
  buzzerOn = buzzerState;

  panServo.write(currentX);
  tiltServo.write(currentY);

  if (buzzerOn) {
    buzzerTone(BUZZER_FREQUENCY);
  } else {
    buzzerOff();
  }
}

// Expects tokens like: X<angle>,Y<angle>,B<0|1>
// Example line: "X120,Y60,B1"
static void processPacket(char *packet) {
  int x = currentX;
  int y = currentY;
  bool buzzerState = buzzerOn;

  char *token = strtok(packet, ",");
  while (token != NULL) {
    while (*token == ' ' || *token == '\t') {
      token++;
    }

    if (*token == 'X' || *token == 'x') {
      x = atoi(token + 1);
    } else if (*token == 'Y' || *token == 'y') {
      y = atoi(token + 1);
    } else if (*token == 'B' || *token == 'b') {
      buzzerState = atoi(token + 1) != 0;
    }

    token = strtok(NULL, ",");
  }

  applyOutputs(x, y, buzzerState);

  Serial.print("ACK X");
  Serial.print(currentX);
  Serial.print(" Y");
  Serial.print(currentY);
  Serial.print(" B");
  Serial.println(buzzerOn ? 1 : 0);
}

void setup() {
  Serial.begin(115200);
  Serial.setTimeout(20);

  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);

  panServo.setPeriodHertz(50);
  tiltServo.setPeriodHertz(50);
  panServo.attach(PAN_SERVO_PIN, 500, 2400);
  tiltServo.attach(TILT_SERVO_PIN, 500, 2400);

  pinMode(BUZZER_PIN, OUTPUT);
  ledcAttach(BUZZER_PIN, BUZZER_FREQUENCY, BUZZER_LEDC_RES_BITS);

  applyOutputs(HOME_X, HOME_Y, false);
  delay(500);
  Serial.println("Human head tracker ready (send: X<0-180>,Y<0-180>,B<0/1>)");
}

void loop() {
  static char buffer[64];

  if (Serial.available() <= 0) {
    return;
  }

  size_t len = Serial.readBytesUntil('\n', buffer, sizeof(buffer) - 1);
  if (len == 0) {
    return;
  }

  buffer[len] = '\0';
  char *line = buffer;
  while (*line == ' ' || *line == '\r' || *line == '\n' || *line == '\t') {
    line++;
  }

  if (*line == '\0') {
    return;
  }

  processPacket(line);
}
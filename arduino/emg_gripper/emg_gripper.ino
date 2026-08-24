// EMG gripper firmware for Arduino Uno R3.
// Streams raw EMG readings from the MyoWare 2.0 sensor (A0) over serial
// and drives the gripper servo (pin 9) from angle commands sent by the
// Python controller.

#include <Servo.h>

Servo myServo;
int currentAngle = 95;

void setup() {
  Serial.begin(115200);
  myServo.attach(9);
  myServo.write(currentAngle);
}

void loop() {
  // Send EMG reading
  int emgValue = analogRead(A0);
  Serial.println(emgValue);

  // Check for angle command from Python
  if (Serial.available() > 0) {
    int angle = Serial.parseInt();
    if (angle >= 0 && angle <= 180) {
      myServo.write(angle);
      currentAngle = angle;
    }
  }
}

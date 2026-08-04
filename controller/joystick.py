import pygame

class XboxController():
    def __init__(self):
        pygame.init()
        pygame.joystick.init()

        joystick = pygame.joystick.Joystick(0)
        joystick.init()

        pygame.event.pump()

        self.left_y = -joystick.get_axis(1)
        self.left_x = joystick.get_axis(0)
        self.right_x = joystick.get_axis(3)
    
        self.vx = self.left_y * 1.5
        self.vy = self.left_x * 0.8
        self.yaw = self.right_x * 0.7
    
    def get_x_velocity():
        pass
    
    def get_y_velocity():
        pass
    
    def get_z_velocity():
        pass


if __name__ == "__main__":
    joystick = XboxController()
    while True:
        for event in pygame.event.get():
            print(event.axis, event.value)
from vispy import app

app.use_app("pyglet")  # instead of pyqt6

c = app.Canvas(title="VisPy OK (pyglet)", size=(400, 400))
c.show()
app.run()

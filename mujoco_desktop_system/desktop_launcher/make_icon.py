"""Build the small code-drawn application icon; no external image assets."""
from pathlib import Path
from PIL import Image, ImageDraw


def main():
    image = Image.new('RGBA', (1024, 1024))
    draw = ImageDraw.Draw(image)
    scale = 4
    draw.rounded_rectangle((16, 16, 1008, 1008), 208, fill='#172435')

    def stroke(points, color, width):
        pts = [(int(x*scale), int(y*scale)) for x, y in points]
        w = width*scale
        draw.line(pts, fill=color, width=w, joint='curve')
        for x, y in pts:
            draw.ellipse((x-w/2, y-w/2, x+w/2, y+w/2), fill=color)

    stroke([(128, 43), (128, 94), (116, 117), (82, 147), (69, 204)], '#BDEBF2', 15)
    stroke([(128, 94), (140, 117), (174, 147), (188, 204)], '#BDEBF2', 15)
    stroke([(82, 147), (48, 162)], '#57C2D0', 11)
    stroke([(77, 168), (106, 191)], '#57C2D0', 11)
    stroke([(174, 147), (208, 161)], '#57C2D0', 11)
    stroke([(181, 175), (153, 198)], '#57C2D0', 11)
    draw.ellipse((159*scale, 132*scale, 189*scale, 162*scale), fill='#FFB44F')
    icon = image.resize((256, 256), Image.Resampling.LANCZOS)
    destination = Path(__file__).with_name('app.ico')
    icon.save(destination, sizes=[(v, v) for v in (16, 24, 32, 48, 64, 128, 256)])


if __name__ == '__main__':
    main()

"""Compact native controls; the existing V1 controller owns all robot math."""
import math
import time

BG = (.075, .075, .085, 1.)
PANEL = (.15, .15, .17, 1.)
EDGE = (.34, .35, .39, 1.)
TEXT = (.93, .94, .96, 1.)
MUTED = (.66, .69, .74, 1.)
GREEN = (.20, .58, .36, 1.)


class NativeControls:
    def __init__(self, area, state, bridge):
        self.area, self.state, self.bridge = area, state, bridge
        self.dragging, self.vector = None, [0., 0.]
        self.feed, self.hover, self.closed, self._shader = 0, None, False, None

    def layout(self):
        """Pixel geometry, without scaling readable text down with the panel."""
        if getattr(self.area, 'type', 'VIEW_3D') != 'VIEW_3D':
            return None
        region = next((r for r in self.area.regions if r.type == 'WINDOW'), None)
        if region is None or region.width < 1 or region.height < 1:
            return None
        width, height = region.width, region.height
        split, gap = width*.48, 5.
        left_cell = (split-20)/2
        radius = min(78., height*.25, left_cell*.39)
        centers = [(10+left_cell*(i+.5), height*.49, radius) for i in range(2)]
        bx, bw = split+8, (width-split-25)/2
        bh, top = min(34., max(24., (height-75)/5-5)), height-50
        def rect(col, row, span=1):
            return bx+col*(bw+gap), top-bh-row*(bh+gap), bw*span+gap*(span-1), bh
        buttons = {name: rect(col,row) for name,col,row in (
            ('passive_lock',0,0), ('lung',1,0), ('hold',0,2), ('center',1,2),
            ('feed_back',0,3), ('feed_forward',1,3), ('reset',0,4), ('stop',1,4))}
        buttons['pose_editor'] = rect(0,1,2)
        return dict(region=region, scale=1., origin=(0.,0.), compasses=centers,
                    buttons=buttons, split=split, font=12 if bw<150 else 14)

    def _available(self):
        stamp = self.state.get('_received_ns', 0)
        return bool(self.state.get('echo', {}).get('controls_available') and stamp and
                    time.monotonic_ns()-stamp < 2_000_000_000)

    def _send(self, action, **payload):
        if not self.closed:
            self.bridge.send_control(action, **payload)

    def _release(self):
        if self.dragging is not None:
            self._send('compass', index=self.dragging, vector=self.vector[:], dragging=False)
            self.dragging = None
        if self.feed:
            self._send('feed', value=0)
            self.feed = 0

    @staticmethod
    def _contains(rect, x, y):
        rx, ry, width, height = rect
        return rx <= x <= rx+width and ry <= y <= ry+height

    def _move(self, x, y, geometry):
        cx, cy, radius = geometry['compasses'][self.dragging]
        vx, vy = (x-cx)/radius, (y-cy)/radius
        norm = max(1., math.hypot(vx, vy))
        self.vector[:] = [vx/norm, vy/norm]
        self._send('compass', index=self.dragging, vector=self.vector[:], dragging=True)

    def handle_event(self, event):
        if self.closed:
            return False
        if event.type in ('WINDOW_DEACTIVATE', 'WINDOW_CLOSE'):
            self._release()
            return False
        geometry = self.layout()
        if geometry is None:
            self._release()
            return False
        region = geometry['region']
        x, y = event.mouse_x-region.x, event.mouse_y-region.y
        inside = 0 <= x < region.width and 0 <= y < region.height
        self.hover = next((k for k, r in geometry['buttons'].items()
                           if self._contains(r, x, y)), None) if inside else None
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            owned = self.dragging is not None or bool(self.feed)
            self._release()
            return inside or owned
        if event.type == 'MOUSEMOVE' and self.dragging is not None:
            if self._available():
                self._move(x, y, geometry)
            else:
                self._release()
            return True
        if not inside:
            return False
        if event.type == 'RIGHTMOUSE' and event.value == 'PRESS':
            if self._available():
                self._send('hold', enabled=not self.state.get('echo', {}).get('hold', False))
            return True
        if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            name = self.hover
            if not self._available() and name not in ('stop', 'reset', 'pose_editor'):
                return True
            if name:
                echo = self.state.get('echo', {})
                if name in ('feed_back', 'feed_forward'):
                    self._release()
                    self.feed = -1 if name == 'feed_back' else 1
                    self._send('feed', value=self.feed)
                elif name == 'hold':
                    self._send('hold', enabled=not echo.get('hold', False))
                elif name == 'passive_lock':
                    self._send('passive_lock', enabled=not echo.get('passive_debug_locked', False))
                elif name == 'lung':
                    self._send('lung', enabled=not echo.get('lung_model_enabled', False))
                else:
                    self._release()
                    self._send(name)
            else:
                for index, (cx, cy, radius) in enumerate(geometry['compasses']):
                    if math.hypot(x-cx, y-cy) <= radius:
                        self._release()
                        self.dragging = index
                        self._move(x, y, geometry)
                        break
            return True
        # Keep camera navigation out of the control region. Keyboard bindings
        # are deliberately left to the existing Blender keyboard bridge.
        return event.type in ('MOUSEMOVE', 'LEFTMOUSE', 'RIGHTMOUSE', 'MIDDLEMOUSE',
                              'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'TRACKPADPAN', 'TRACKPADZOOM')

    def tick(self):
        if not self.closed:
            if not self._available():
                self._release()
            self.area.tag_redraw()

    def _shape(self, mode, vertices, color):
        from gpu_extras.batch import batch_for_shader
        self._shader.bind()
        self._shader.uniform_float('color', color)
        batch_for_shader(self._shader, mode, {'pos': vertices}).draw(self._shader)

    def _rect(self, rect, color):
        x,y,w,h = rect
        self._shape('TRIS', [(x,y),(x+w,y),(x+w,y+h),(x,y),(x+w,y+h),(x,y+h)], color)

    def _circle(self, cx, cy, radius, color, fill=False):
        ring = [(cx+math.cos(i*math.tau/48)*radius, cy+math.sin(i*math.tau/48)*radius) for i in range(49)]
        self._shape('TRIS' if fill else 'LINE_STRIP',
                    [p for a,b in zip(ring,ring[1:]) for p in ((cx,cy),a,b)] if fill else ring, color)

    @staticmethod
    def _text(x, y, text, size=14, color=TEXT, align='LEFT'):
        import blf
        blf.size(0, max(10.,size))
        if align != 'LEFT':
            width = blf.dimensions(0, str(text))[0]
            x -= width/2 if align == 'CENTER' else width
        blf.color(0,*color)
        blf.position(0,x,y,0)
        blf.draw(0,str(text))

    def draw(self):
        import bpy
        import gpu
        if self.closed or bpy.context.area != self.area or self.state.get('_offscreen_capture'):
            return
        g = self.layout()
        if g is None:
            return
        if self._shader is None:
            self._shader = gpu.shader.from_builtin('UNIFORM_COLOR')
        region, echo, available = g['region'], self.state.get('echo',{}), self._available()
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('NONE')
        gpu.state.line_width_set(1.)
        try:
            self._rect((0,0,region.width,region.height),BG)
            self._text(12,region.height-24,'Robot Control' if available else 'Motion unavailable',14,
                       TEXT if available else (1.,.67,.38,1.))
            self._text(region.width-12,region.height-24,
                       f"Feed {float(self.state.get('feed_actual',0))*1000:.1f} mm",13,TEXT,'RIGHT')
            captions = dict(passive_lock='PASSIVE LOCK: '+('ON' if echo.get('passive_debug_locked') else 'OFF'),
                lung='LUNG / WALL: '+('ON' if echo.get('lung_model_enabled') else
                     'NAV' if echo.get('lung_collision_enabled') else 'OFF'),
                pose_editor='INITIAL POSE EDITOR',hold='HOLD: '+('ON' if echo.get('hold') else 'OFF'),
                feed_back='RETRACT (HOLD)',feed_forward='ADVANCE (HOLD)',
                center='CENTER [E]',reset='RESET [R]',stop='STOP MOTION')
            active_names = {name for name,value in (
                ('passive_lock',echo.get('passive_debug_locked')),('lung',echo.get('lung_model_enabled')),
                ('hold',echo.get('hold')),('feed_back',self.feed==-1),('feed_forward',self.feed==1)) if value}
            for name,rect in g['buttons'].items():
                x,y,w,h = rect
                enabled = available or name in ('stop','reset','pose_editor')
                fill = GREEN if name in active_names else (.30,.15,.15,1.) if name=='stop' else PANEL
                if name==self.hover and enabled:
                    fill = tuple(min(1.,v+.065) for v in fill[:3])+(1.,)
                self._rect(rect,EDGE)
                self._rect((x+1,y+1,w-2,h-2),fill)
                self._text(x+w/2,y+(h-g['font'])/2+2,captions[name],g['font'],TEXT if enabled else MUTED,'CENTER')
            for i,(cx,cy,r) in enumerate(g['compasses']):
                self._text(cx,cy+r+12,'Proximal' if i==0 else 'Distal',13,TEXT,'CENTER')
                self._circle(cx,cy,r,PANEL,True)
                self._circle(cx,cy,r,EDGE)
                self._circle(cx,cy,r*.5,(.25,.26,.29,1.))
                self._shape('LINES',[(cx-r,cy),(cx+r,cy),(cx,cy-r),(cx,cy+r)],(.25,.26,.29,1.))
                color = (.90,.32,.87,1.) if i==0 else (.96,.57,.23,1.)
                for j,deg in enumerate((0,120,240) if i==0 else (60,180,300)):
                    a = math.radians(deg)
                    wx,wy = cx+math.cos(a)*(r-9),cy+math.sin(a)*(r-9)
                    self._circle(wx,wy,3,color,True)
                    self._text(wx,wy+6,'W'+str(i*3+j+1),10,TEXT,'CENTER')
                vector = self.vector if self.dragging==i else echo.get('compass_vectors',[[0,0],[0,0]])[i]
                px,py = cx+float(vector[0])*r,cy+float(vector[1])*r
                self._shape('LINES',[(cx,cy),(px,py)],(.97,.82,.24,1.))
                self._circle(px,py,6,(1.,.47,.10,1.),True)
                for dy,key,label in ((-20,'bend_target_deg','Target'),(-37,'bend_actual_deg','Actual')):
                    value = echo.get(key,[None,None])[i]
                    self._text(cx,cy-r+dy,f'{label} '+('--' if value is None else f'{value:.1f}')+' deg',
                               11,MUTED if key=='bend_target_deg' else (.47,.92,.65,1.),'CENTER')
            self._text(12,10,'WASD / IJKL | Right click: hold',10,MUTED)
        finally:
            gpu.state.line_width_set(1.)
            gpu.state.blend_set('NONE')

    def close(self):
        if not self.closed:
            self._release()
            self.closed = True

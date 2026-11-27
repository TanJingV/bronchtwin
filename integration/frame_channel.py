"""Single-writer RGB frame mailbox. Shared memory is owned by the workbench."""
from multiprocessing.shared_memory import SharedMemory
import struct
import sys
import numpy as np

HEADER = struct.Struct('<QdQ7d')
FRAME_SIZES = {'tip': (480, 480), 'overview': (640, 480)}


class FrameReader:
    def __init__(self, name, width=640, height=480, create=False):
        self.width, self.height = width, height
        # An independent Blender process must not unlink its parent’s mailbox on exit.
        tracking = {'track': create} if sys.version_info >= (3, 13) else {}
        self.memory = SharedMemory(name=name, create=create, size=HEADER.size+width*height*3, **tracking)
        self.owner = create
        self.last_sequence = 0
        if create:
            self.memory.buf[:] = b'\0' * len(self.memory.buf)

    def read(self):
        first = HEADER.unpack_from(self.memory.buf)
        sequence = first[0]
        if not sequence or sequence % 2 or sequence == self.last_sequence:
            return None
        rgb = np.ndarray((self.height,self.width,3), np.uint8,
                         buffer=self.memory.buf, offset=HEADER.size).copy()
        if struct.unpack_from('<Q',self.memory.buf)[0] != sequence:
            return None
        self.last_sequence = sequence
        return dict(rgb=rgb, sim_time=first[1], frame=first[2],
                    camera_pos=list(first[3:6]), camera_quat=list(first[6:10]))

    def close(self):
        self.memory.close()
        if self.owner:
            try: self.memory.unlink()
            except FileNotFoundError: pass


class FrameWriter(FrameReader):
    def write(self, rgb, sim_time, frame, camera_pos=None, camera_quat=None):
        rgb = np.asarray(rgb, dtype=np.uint8)
        if rgb.shape != (self.height,self.width,3):
            raise ValueError(f'Expected {(self.height,self.width,3)}, received {rgb.shape}')
        sequence = struct.unpack_from('<Q',self.memory.buf)[0] + 1
        if not sequence % 2: sequence += 1
        pos = [0.,0.,0.] if camera_pos is None else list(camera_pos)
        quat = [1.,0.,0.,0.] if camera_quat is None else list(camera_quat)
        HEADER.pack_into(self.memory.buf,0,sequence,float(sim_time),int(frame),*pos,*quat)
        np.ndarray(rgb.shape,np.uint8,buffer=self.memory.buf,offset=HEADER.size)[:] = rgb
        struct.pack_into('<Q',self.memory.buf,0,sequence+1)

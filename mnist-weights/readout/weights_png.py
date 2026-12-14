"""Lossless 16-bit RGB parameter serialization. No resampling."""
import struct
import zlib
from prepare import ROOT,np,torch


def chunk(tag, data):
    return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data))


def save(path,q):
    v=np.rint(q*200000).astype(np.int32)
    assert abs(v).max()<=65535
    np.testing.assert_allclose(q,v/200000,rtol=0,atol=1e-12)
    rgb=np.stack([v.clip(0),np.zeros_like(v),(-v).clip(0)],axis=-1).astype('>u2')
    ihdr=struct.pack('>IIBBBBB',241,10,16,2,0,0,0)
    payload=b''.join(b'\x00'+row.tobytes() for row in rgb)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',ihdr)+
                     chunk(b'tEXt',b'Description\x00Rows 0-9; bias then 240 weights; (R16-B16)/200000')+
                     chunk(b'IDAT',zlib.compress(payload))+chunk(b'IEND',b''))


def load(path):
    data=path.read_bytes()
    assert data[:8]==b'\x89PNG\r\n\x1a\n'
    i=8
    raw=b''
    while i<len(data):
        size,tag=struct.unpack_from('>I4s',data,i)
        value=data[i+8:i+8+size]
        assert zlib.crc32(tag+value)==struct.unpack_from('>I',data,i+8+size)[0]
        if tag==b'IHDR':
            assert struct.unpack('>IIBBBBB',value)==(241,10,16,2,0,0,0)
        if tag==b'IDAT':
            raw+=value
        i+=12+size
    scan=np.frombuffer(zlib.decompress(raw),np.uint8).reshape(10,1447)
    assert (scan[:,0]==0).all()
    rgb=scan[:,1:].copy().view('>u2').reshape(10,241,3).astype(np.int32)
    return (rgb[:,:,0]-rgb[:,:,2])/200000


if __name__=='__main__':
    p=ROOT/'linear.png'
    a=np.load(ROOT/'linear.npz')
    save(p,np.column_stack([a['b'],a['W']]))
    q=load(p).astype(np.float32)
    net=torch.jit.load(str(ROOT/'cnn.pt'))
    np.testing.assert_array_equal(q[:,0],net.bias.numpy())
    np.testing.assert_array_equal(q[:,1:],net.weight.numpy())
    print('All 2410 PNG parameters match the deployed layer.')

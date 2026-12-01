"""Packed, frame-addressable depth-guided centers for a frozen study split."""

import hashlib
import json
import os
from pathlib import Path
import sqlite3

import numpy as np

from .nuscenes_depth import DEPTH_SETTINGS


class CenterCache:
    def __init__(self, path, mode, count, seed, pc_range, manifests=None):
        self.path = Path(path).resolve()
        self.spec = dict(schema=1, depth=DEPTH_SETTINGS, mode=mode, count=count,
                         seed=seed, pc_range=list(pc_range))
        self.manifests = manifests
        self.connection = None
        self.pid = None

    def _connect(self):
        if self.connection is not None and self.pid == os.getpid():
            return self.connection
        self.close()
        uri = self.path.as_uri() + ('?mode=ro' if self.manifests is None else '?mode=rwc')
        connection = sqlite3.connect(uri, uri=True, timeout=30)
        try:
            if self.manifests is not None:
                with connection:
                    connection.execute('CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, value TEXT NOT NULL)')
                    connection.execute('''CREATE TABLE IF NOT EXISTS centers (
                        frame TEXT PRIMARY KEY, xyz BLOB NOT NULL, stats TEXT NOT NULL, sha256 TEXT NOT NULL
                    )''')
                    meta = dict(spec=self.spec, manifests=self.manifests)
                    connection.execute('INSERT OR IGNORE INTO metadata VALUES (1, ?)',
                                       (json.dumps(meta, sort_keys=True),))
            row = connection.execute('SELECT value FROM metadata WHERE id = 1').fetchone()
            metadata = json.loads(row[0]) if row else {}
            if (metadata.get('spec') != self.spec or not isinstance(metadata.get('manifests'), dict)
                    or (self.manifests is not None and metadata['manifests'] != self.manifests)):
                raise ValueError(f'Center cache settings or manifests differ: {self.path}')
        except BaseException:
            connection.close()
            raise
        self.manifest_hashes = metadata['manifests']
        self.connection = connection
        self.pid = os.getpid()
        return connection

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def read(self, frame):
        row = self._connect().execute('SELECT xyz, stats, sha256 FROM centers WHERE frame = ?',
                                      (frame,)).fetchone()
        if row is None:
            raise KeyError(f'Missing packed centers for frame {frame}')
        xyz, stats, checksum = row
        if (len(xyz) != self.spec['count'] * 3 * 4
                or hashlib.sha256(frame.encode() + xyz + stats.encode()).hexdigest() != checksum):
            raise ValueError(f'Corrupt packed centers for frame {frame}')
        points = np.frombuffer(xyz, dtype='<f4').reshape(self.spec['count'], 3).copy()
        return points, json.loads(stats)

    def validate_split(self, split, manifest_hash, frames):
        self._connect()
        if self.manifest_hashes.get(split) != manifest_hash:
            raise ValueError(f'Center cache does not match the frozen {split} manifest')
        for frame in frames:
            self.read(frame['sample_idx'])

    def write(self, frame, points, stats):
        if (points.shape != (self.spec['count'], 3) or points.dtype != np.float32
                or not np.isfinite(points).all() or np.any((points < 0) | (points > 1))):
            raise ValueError(f'Expected normalized float32 centers for frame {frame}')
        xyz = points.astype('<f4', copy=False).tobytes()
        stats = json.dumps(stats, sort_keys=True, allow_nan=False)
        checksum = hashlib.sha256(frame.encode() + xyz + stats.encode()).hexdigest()
        connection = self._connect()
        with connection:
            connection.execute('INSERT INTO centers VALUES (?, ?, ?, ?)', (frame, xyz, stats, checksum))

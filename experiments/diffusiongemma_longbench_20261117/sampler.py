"""Coordinate-bound real-row observer; native sampler mathematics unchanged."""
from experiments.diffusiongemma_fresh_20261113.sampler import Gate as FreshGate, install


class Gate(FreshGate):
    def clear(self):
        super().clear()
        self.coordinates = None

    def bind(self, start, length):
        if length < 1 or start < 0:
            raise ValueError('invalid real canvas coordinates')
        coordinates = (start, start + length)
        if self.coordinates != coordinates:
            self.clear()
            self.coordinates = coordinates

    def observe(self, accepted, top, prob):
        if self.coordinates is None:
            raise RuntimeError('bind real rows before sampler observation')
        n = self.coordinates[1] - self.coordinates[0]
        if min(accepted.numel(), top.numel(), prob.numel()) < n:
            raise ValueError('observer shorter than real canvas')
        return super().observe(accepted.reshape(-1)[:n], top.reshape(-1)[:n], prob.reshape(-1)[:n])

    def weights(self, n, device):
        if self.coordinates is None or n != self.coordinates[1] - self.coordinates[0]:
            raise ValueError('gate/query coordinate mismatch')
        return super().weights(n, device)

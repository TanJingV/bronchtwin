"""Shared connection factory used by the real UI and simulation bridge."""
import Trio_UnifiedApi as TUA


def EventHandler(event_type, value, message):
    if event_type in (TUA.EventType.Error, TUA.EventType.Warning):
        print('MC Error: (%x) %s' % (value, message))
    elif event_type == TUA.EventType.Message:
        print('MC Message:', message)


def create_mc_connection(endpoint):
    endpoint = endpoint.strip()
    if endpoint.upper() == 'PCMCAT':
        return TUA.TrioConnectionPCMCAT(EventHandler)
    if endpoint.upper() == 'FLEX7':
        return TUA.TrioConnectionFlex7(EventHandler)
    return TUA.TrioConnectionTCP(EventHandler, endpoint)

"""Attempt history lives outside immutable training/evaluation inventories."""
from datetime import datetime, timezone
import os
import socket
import uuid

from .provenance import root_of, sealed, write_immutable


def begin(cfg,item,action,resume):
    path=root_of(cfg)/'attempts'/item['phase']/item['run_id']/uuid.uuid4().hex
    record=sealed({'run_id':item['run_id'],'phase':item['phase'],'seed':item['seed'],
        'variant_sha256':item['numerical_recipe_sha256'],'action':action,'resume_requested':resume,
        'started_utc':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'host':socket.gethostname(),
        'resume_semantics':'last_completed_epoch; no exact mid-epoch recovery claimed','status':'running'})
    write_immutable(path/'started.json',record)
    return path,record


def finish(attempt,status,error=None):
    path,started=attempt
    record=sealed({'started_sha256':started['sha256'],'status':status,
        'finished_utc':datetime.now(timezone.utc).isoformat(),
        'exception':type(error).__name__ if error else None,'message':str(error) if error else None})
    write_immutable(path/'finished.json',record)
    return record

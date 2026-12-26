"""Slicer logic.  ``Selection`` is a plain dataclass so it can be unit-tested."""
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Selection:
    date_start: pd.Timestamp
    date_end: pd.Timestamp
    categories: list = field(default_factory=list)
    levels: list = field(default_factory=list)
    types: list = field(default_factory=list)
    payments: list = field(default_factory=list)
    expertise: list = field(default_factory=list)
    genders: list = field(default_factory=list)
    age_range: tuple = (0, 200)
    segments: list = field(default_factory=list)
    tiers: list = field(default_factory=list)


def full_selection(master: pd.DataFrame, students: pd.DataFrame) -> Selection:
    """Selection that keeps everything (used as default and in tests)."""
    return Selection(
        date_start=master["TransactionDate"].min(), date_end=master["TransactionDate"].max(),
        categories=sorted(master["CourseCategory"].unique()),
        levels=sorted(master["CourseLevel"].unique()), types=sorted(master["CourseType"].unique()),
        payments=sorted(master["PaymentMethod"].unique()), expertise=sorted(master["TeacherExpertise"].unique()),
        genders=sorted(students["Gender"].unique()), age_range=(int(students["Age"].min()), int(students["Age"].max())),
        segments=sorted(students["Segment"].unique()), tiers=sorted(students["Engagement_Tier"].unique()))


def apply_selection(master: pd.DataFrame, students: pd.DataFrame, sel: Selection):
    """Return (filtered enrollments, filtered students that appear in them)."""
    ok_students = students[
        students["Gender"].isin(sel.genders)
        & students["Age"].between(*sel.age_range)
        & students["Segment"].isin(sel.segments)
        & students["Engagement_Tier"].isin(sel.tiers)]
    m = master[
        master["TransactionDate"].between(sel.date_start, sel.date_end)
        & master["CourseCategory"].isin(sel.categories)
        & master["CourseLevel"].isin(sel.levels)
        & master["CourseType"].isin(sel.types)
        & master["PaymentMethod"].isin(sel.payments)
        & master["TeacherExpertise"].isin(sel.expertise)
        & master["UserID"].isin(ok_students["UserID"])]
    return m.copy(), ok_students[ok_students["UserID"].isin(m["UserID"])].copy()


def previous_period(master, students, sel: Selection):
    """Same filters, shifted back by the length of the selected date window."""
    span = sel.date_end - sel.date_start + pd.Timedelta(days=1)
    prev = Selection(**{**sel.__dict__, "date_start": sel.date_start - span, "date_end": sel.date_start - pd.Timedelta(days=1)})
    m, _ = apply_selection(master, students, prev)
    return m
